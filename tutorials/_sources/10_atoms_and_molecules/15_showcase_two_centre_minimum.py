# %% [markdown]
# The molecular direction of the library's question layer asks what molecular structure does to strong-field emission.
# Its
# certified question, `two_centre_minimum`, takes the simplest molecule, H$_2^+$ aligned with the field, and asks where
# its harmonic spectrum has the **two-centre interference minimum**: the electron that returns to the molecule
# recombines at both nuclei, and the two emissions cancel when the returning wave's phase difference between the
# centres is $\pi$. In the plane-wave picture that is $kR\cos\theta = \pi$; what $k$ is, though, is the question.
# With $k = \sqrt{2\omega}$ (the electron's momentum at the nuclei, its kinetic energy plus the binding energy) the
# minimum lies at $\omega = \pi^2/2R^2$; with the strong-field approximation's asymptotic momentum
# $k = \sqrt{2(\omega - I_p)}$ it lies $I_p$ higher. The two ends bracket the answer.
#
# The answer comes from the 3D partial-wave TDSE of the molecule (10.12), driven by one half-cycle so that a single
# short trajectory contributes (van der Zwan and Lein, arXiv:1006.1824; a preprint in the library's registry), and
# divided by the same run of a one-centre atom with the same $I_p$, whose spectrum has no structural minimum.
#
# **You will learn**
# - how a showcase question starts from a preset scenario and ends with a certified answer: value, validity
#   diagnostics, convergence certificates, the evidence behind the model;
# - where the 3D minimum lies in the $kR = \pi$ bracket, and how far the plane-wave SFA prediction misses it;
# - what the certificate checks (the partial-wave cutoff) and how the answer compares with the library's stored
#   certificate.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.tdse3d` (`molecular`,
# `molecular_spectra`, `solver`), `ultrafastq.semiclassical.qrs_molecular`, `ultrafastq.benchmarks.claims`, `ultrafastq.viz`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.questions import ask
from ultrafastq.scenario import Scenario, preset_notes
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
print("van der Zwan and Lein (arXiv:1006.1824):", uq.provenance.status_of("1006.1824"))

# %% [markdown]
# ## 1. The preset scenario
#
# `Scenario.preset("h2plus-bsv")` is the molecular scenario of the molecular direction. Every field states where it
# comes
# from: here all are the preset's stated assumptions (H$_2^+$ at its equilibrium distance $R = 2$ bohr, aligned with
# the field, 780 nm, $2\times10^{14}$ W/cm²), and the medium and the detector are left unstated (a single molecule).
# The driver is bright squeezed vacuum for the other molecular question; `two_centre_minimum` uses the mean intensity and
# the wavelength, since the single-trajectory drive is a constant-amplitude half-cycle.

# %%
sc = Scenario.preset("h2plus-bsv")
for name, note in preset_notes("h2plus-bsv").items():
    print(f"{name:30s} {note}")
print("\ntarget:", sc.target.build())

# %% [markdown]
# The preset as `Scenario.draw` draws it from its plain data: the single-mode BSV driver at 780 nm and
# $2\times10^{14}$ W/cm², H$_2^+$ at $R = 2$ bohr aligned with the field, each value marked with where it comes
# from.

# %%
sc.draw()

# %% [markdown]
# ## 2. The certified answer
#
# `ask("two_centre_minimum", sc, certify=True)` runs the molecule and the same-$I_p$ atom at the question's default
# grid (partial waves $l \le 40$, $\Delta r = 0.05$ bohr, the absorber from 45 bohr, $\Delta t = 0.025$ a.u.),
# locates the minimum of their burst ratio in 1-2.6 a.u., and certifies it by repeating the whole computation with
# the partial-wave cutoff reduced by 10: the two positions must agree within 0.05 a.u. The answer carries its
# validity diagnostics (is the minimum inside the $kR = \pi$ bracket? does the grid hold the electron's excursion?),
# the convergence certificate and the evidence (the classes of the validation checks behind the model). About two
# minutes.

# %%
def show(answer):
    """The certified answer: value, validity diagnostics, convergence certificates and evidence."""
    def fmt(x):
        return f"{x:.4g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
    print(answer.summary())
    print(f"validity verdict: {answer.validity.verdict}")
    for name, (value, threshold, ok) in answer.validity.diagnostics.items():
        print(f"  validity diagnostic  {name}: {fmt(value)} (threshold {fmt(threshold)}) {'ok' if ok else 'FAILS'}")
    for c in answer.certificates:
        print(f"  convergence certificate  {c.parameter} {list(c.schedule)} -> {[round(x, 4) for x in c.observable]}, "
              f"tolerance {c.tolerance:.3g}, converged: {c.converged}")
    print("  evidence (checks by class):", {k: v for k, v in answer.evidence["by_class"].items() if v})
    print("  extras:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in answer.extra.items()})


t0 = time.perf_counter()
a = ask("two_centre_minimum", sc, certify=True)
print(f"({time.perf_counter() - t0:.0f} s)")
show(a)

# %% [markdown]
# The question's figure as `viz.explain` draws it with this answer. The setup is the scenario under the drive the
# answer's route used, a constant-amplitude sine of 1.25 cycles (drawn flat), with a note on the target where the
# answer's inputs replace the scenario's value ($l_{\max}$ = 40, not the 50 the scenario assumes). The mechanism is
# the two-centre interference of its kinds, drawn with the view's own Gaussian bound state ($I_p$ = 30.004 eV); its
# badge reads "caution": with $\Omega = I_p + k^2/2$ the minimum's order, H40.0, lies within 10 % of the cutoff,
# H41.5. The observable is the answer itself, the photon energy of the minimum, 1.291 a.u. (35.1 eV, H22.1), with
# its interval and the inputs it was computed at; its badge reads "valid".

# %%
explained = viz.explain(sc, answer=a)
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# The answer's validity as its result view draws it: the verdict and the two diagnostics against their thresholds,
# the minimum inside the $kR = \pi$ bracket and the grid holding the electron's excursion.

# %%
viz.draw(a.validity)

# %% [markdown]
# The minimum lies at 1.291 a.u. (35.1 eV, about harmonic 22), 5 % of the way into the bracket from its
# $k = \sqrt{2\omega}$ end, and 40 times below the band's median: a deep, structural minimum. Both validity diagnostics
# hold, and the certificate is converged (the cutoffs 30 and 40 give the same position).
#
# ## 3. Against the stored certificate
#
# The library keeps the certified answers of its showcase questions (`benchmarks/data/certificates`, the numbers its
# papers print), computed with the same preset and inputs. `load_certificate` reads it.

# %%
from ultrafastq.benchmarks.claims import load_certificate

stored = load_certificate("two_centre_minimum")
print(f"stored: {stored['value']:.6f} {stored['units']} (library {stored['library_version']}, {stored['created_utc']}), "
      f"verdict {stored['verdict']}, certificate {stored['certificates'][0]['parameter']} "
      f"{stored['certificates'][0]['schedule']} converged: {stored['certificates'][0]['converged']}")
print(f"this run: {a.value:.6f} {a.units}; difference {a.value - stored['value']:+.1e} a.u.")
print("same scenario:", stored["scenario_fingerprint"] == a.scenario_fingerprint)

# %% [markdown]
# ## 4. The comparison that makes the point: 3D against plane waves
#
# The plane-wave picture puts the minimum where the recombination dipole of the two-centre orbital vanishes.
# `semiclassical.qrs_molecular` finds that zero for the LCAO $\sigma_g$ of hydrogen 1s functions: $kR = \pi$ in the
# velocity form (the length form's zero lies further out, at $kR = 4.3$). Where it lands in photon energy depends on the
# momentum one assigns: the strong-field approximation's $k = \sqrt{2(\omega - I_p)}$ puts it at the top of the
# bracket, more than 1 a.u. above the 3D minimum; $k = \sqrt{2\omega}$ puts it at the bottom, next to it. The 3D TDSE
# decides for the second: near the nuclei the returning electron has gained the binding energy, as van der Zwan and
# Lein found for single trajectories at low harmonics (the library's cell `qrs-molecular-3d-h2plus-minimum`,
# documented). Section 5 draws the ratio itself.

# %%
from ultrafastq.semiclassical import qrs_molecular as qm

R, Ip = 2.0, a.extra["Ip"]
sigma_g = qm.two_centre_orbital(R, 1.0, parity="g", radial="slater")
plane_wave = {}
for form in ("velocity", "length"):
    k0 = float(qm.dipole_zeros(sigma_g, 0.0, (0.3, 4.0), form=form, Ip=Ip, n_scan=300)[0])
    plane_wave[form] = {"k": k0, "sfa": k0**2 / 2 + Ip, "with_Ip": k0**2 / 2}
    print(f"{form:8s} form: zero at k = {k0:.4f} a.u. (k R = {k0 * R:.4f}); photon energy with the SFA's momentum "
          f"{plane_wave[form]['sfa']:.4f} a.u., with k = sqrt(2 w) {plane_wave[form]['with_Ip']:.4f} a.u.")
lo, hi = a.extra["bracket_au"]
print(f"bracket [{lo:.4f}, {hi:.4f}] a.u.; 3D minimum {a.value:.4f} a.u.: "
      f"{plane_wave['velocity']['sfa'] - a.value:.3f} a.u. below the SFA's plane-wave zero")

# %% [markdown]
# The plane-wave picture of this section as the `two_centre` view draws it for the scenario: the $\sigma_g$ of
# hydrogen 1s functions at $R = 2$ with the answer's $I_p$, its velocity-form dipole with the zero at $kR = \pi$,
# and $|d|^2$ of the plane-wave model against the harmonic order at the scenario's 780 nm and $2\times10^{14}$
# W/cm². Its badge reads "caution" for the reason the explanation's mechanism gives: with $\Omega = I_p + k^2/2$ the
# minimum lies within 10 % of the cutoff. The bound state differs from the explanation's (hydrogenic here, Gaussian
# there), so the two $I_p$ differ in the fourth significant digit.

# %%
viz.mechanism(sc, "two_centre", Ip=Ip, model="hydrogenic")

# %% [markdown]
# ## 5. The burst ratio
#
# The same computation by hand, at the certificate's lower rung ($l_{\max} = 30$): a constant-amplitude sine
# $E_0\sin\omega t$ for 1.25 cycles drives one ionization half-cycle; `molecular_tdse_run` propagates H$_2^+$ and
# `TDSE3D` the hydrogenic atom with the same $I_p$ (nuclear charge $\sqrt{2I_p}$); `gated_burst` gates each dipole
# around the first return of the short trajectories (after removing the adiabatic polarization) and Fourier
# transforms it. The log of their ratio, smoothed over 0.05 a.u., has its minimum where the question found it.

# %%
from ultrafastq.tdse3d import TDSE3D, Coulomb
from ultrafastq.tdse3d.molecular import molecular_tdse_run
from ultrafastq.tdse3d.molecular_spectra import gated_burst


class HalfCycleDrive:
    """E0 sin(omega t) for 0 <= t <= 2 pi n_cycles / omega: the single-trajectory drive."""

    def __init__(self, E0, omega, n_cycles):
        self.E0, self.omega, self.n_cycles = E0, omega, n_cycles

    def field(self, t):
        t = np.asarray(t, float)
        return np.where((t >= 0) & (t <= 2 * np.pi * self.n_cycles / self.omega), self.E0 * np.sin(self.omega * t), 0.0)


t0 = time.perf_counter()
E0, omega = float(np.sqrt(sc.driver.mean_intensity_wcm2 / 3.50944758e16)), sc.driver.omega_au
drive = HalfCycleDrive(E0, omega, 1.25)
grid = dict(l_max=30, dr=0.05, r_abs=45.0, width=25.0)
mol = molecular_tdse_run(sc.target.build()["centres"], drive, dt=0.025, pts_per_cycle=400, sigma=-1.3, **grid)
atom = TDSE3D(Coulomb(float(np.sqrt(2 * -mol["energy"]))), **grid).run(drive, dt=0.025, pts_per_cycle=400)
om, B_mol = gated_burst(mol["t"], mol["dipole"], omega, E0)
_, B_atom = gated_burst(atom["t"], atom["dipole"], omega, E0)
with np.errstate(divide="ignore", invalid="ignore"):                  # 0/0 at omega = 0, outside the band
    log_ratio = np.log(np.abs(B_mol) ** 2 / np.abs(B_atom) ** 2)
k_s = max(1, int(0.05 / (om[1] - om[0])))
band = (om >= 1.0) & (om <= 2.6)
smooth = np.convolve(log_ratio, np.ones(k_s) / k_s, mode="same")[band]
w_min = float(om[band][np.argmin(smooth)])
print(f"({time.perf_counter() - t0:.0f} s) molecule E = {mol['energy']:.6f} hartree; minimum of the ratio at "
      f"{w_min:.4f} a.u. (spectral step {om[1] - om[0]:.4f} a.u.)")

fig, ax = plt.subplots()
ax.plot(om[band], smooth / np.log(10), lw=1.2, label=r"3D: $\log_{10}$ molecule / atom (smoothed)")
ax.axvspan(lo, hi, color="0.88", zorder=0, label=r"$kR = \pi$ bracket")
ax.axvline(a.value, color="C3", lw=1.2, label=f"certified minimum ({a.value:.3f} a.u.)")
ax.axvline(plane_wave["velocity"]["sfa"], color="k", ls="--", lw=1, label="plane-wave zero, SFA momentum")
ax.set(xlabel="photon energy (a.u.)", ylabel="burst ratio (decades)", title=r"Aligned H$_2^+$, one short trajectory")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The certified value equal to the stored certificate within 0.01 a.u. (two steps of the spectral grid; the
# certificate's own tolerance is 0.05), for the same scenario; a valid answer with a converged certificate whose two
# rungs agree; the minimum inside the bracket and at least ten times deep; the plane-wave zero at $kR = \pi$
# (velocity form) and the 3D minimum more than 0.8 a.u. below its SFA placement; the hand computation at $l_{\max} =
# 30$ equal to the certificate's lower rung.

# %%
assert abs(a.value - stored["value"]) <= 0.01 and stored["scenario_fingerprint"] == a.scenario_fingerprint
assert a.validity.verdict == "valid" and all(ok for _, _, ok in a.validity.diagnostics.values())
cert = a.certificates[0]
assert cert.converged and abs(cert.observable[0] - cert.observable[-1]) <= cert.tolerance
assert 0.0 <= a.extra["fraction_of_bracket"] <= 1.0 and a.extra["depth"] > 10
assert abs(plane_wave["velocity"]["k"] * R - np.pi) < 1e-8
assert plane_wave["velocity"]["sfa"] - a.value > 0.8
assert abs(w_min - cert.observable[0]) < 1e-9
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - the molecular direction's certified answer: the two-centre minimum of aligned H$_2^+$ at 780 nm and $2\times10^{14}$
# W/cm²
#   lies at 1.291 a.u., inside the $kR = \pi$ bracket next to its $k = \sqrt{2\omega}$ end, converged in the partial
#   waves, equal to the library's stored certificate.
# - The plane-wave SFA with its asymptotic momentum misplaces the minimum by more than 1 a.u.; the momentum at the
#   nuclei includes the binding energy.
# - Limits: aligned molecules (a tilt of 20 degrees already moves the minimum off the bracket, the 400-sample bunching
# runs), one
#   internuclear distance (at $R = 1.8$ bohr the question answers "marginal": the minimum falls below the bracket),
#   one short trajectory. The other molecular question, `noise_induced_even_harmonics`, reads stored half-cycle responses
#   whose registered prediction the 40-cycle runs did not confirm (4.55 times larger), so it is not shown here.
# - Back to the chapter: [10.12 H$_2^+$ in the partial-wave TDSE](12_h2plus_partial_waves.ipynb),
#   [10.13 molecules through PySCF](13_molecules_pyscf.ipynb). The other directions' showcases are in chapters
#   [2](../02_quantum_hhg/README.md), [3](../03_attosecond_quantum_optics/README.md),
#   [4](../04_solids_and_quantum_materials/README.md), [5](../05_propagation_and_decoherence/README.md) and
#   [6](../06_strong_field_quantum_optics/README.md).
