# %% [markdown]
# A simulated strong-field experiment has three parts: the light that drives it (a *driver*), the target it drives (a
# *medium*), and what is recorded (a *measurement*). ultrafastQ keeps them independent, so that any driver works with
# any medium and any detector. `experiment.run_experiment` composes the first two: for bright quantum drivers the
# photon-counting spectrum is, to a stated accuracy, an average of classical single-shot responses over the driver's
# phase-space distribution (Gorlach et al., Nat. Phys. 2023),
#
# $$S(\Omega) = \int dI\, P(I)\, S_{\rm cl}(\Omega; I),$$
#
# exact for drivers with a positive $P$ function (coherent, thermal) and a bright-limit approximation for squeezed
# light. This notebook tours the drivers and the media and runs one composed experiment; the physics of quantum-driven
# high-harmonic generation is chapter 2.
#
# **You will learn**
# - the driver kinds and what each one defines: photon statistics, the shot-to-shot amplitude law, a Gaussian state,
#   a phase-space state, a waveform, and the informative refusals where one does not exist;
# - the media of `ultrafastq.media`, and a single-shot response against the cutoff law;
# - `run_experiment` for four drivers on one gas, with the validity of each average, and a spectrometer that records
#   the result.
#
# Library modules used: `ultrafastq.drivers`, `ultrafastq.media`, `ultrafastq.experiment`, `ultrafastq.povm`,
# `ultrafastq.states`, `ultrafastq.utils`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import drivers, media
from ultrafastq.experiment import run_experiment
from ultrafastq.states import g2_from_pn
from ultrafastq.povm import SpectrometerResponse, from_spectrometer
from ultrafastq.utils import HARTREE_EV, intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
print(f"800 nm, 1.5e14 W/cm^2: omega = {omega:.5f} a.u., E0 = {E0:.5f} a.u.")

# %% [markdown]
# The experiment of sections 3 and 4 as a setup: eight-mode bright squeezed vacuum at $1.5\times10^{14}$ W/cm$^2$
# and 800 nm on a gas jet of hydrogen ($I_p = 0.5$ a.u., the jet's default), recorded by a spectrometer behind 200
# nm of aluminium. The objects are built here for the drawing, with the values the later cells use.

# %%
viz.setup(drivers.BSVDriver(n_modes=8), media.GasJet(Ip=0.5),
          from_spectrometer(omega * HARTREE_EV, response=SpectrometerResponse(filters=(("Al", 200.0),)),
                            dynamic_range_db=30.0),
          run=dict(mean_E0=E0, omega=omega))

# %% [markdown]
# ## 1. The drivers
#
# Every driver offers the same small interface: `photon_distribution(nbar, n_max)`, `amplitude_distribution(mean_E0)`
# (the law of the slowly varying field amplitude, normalized so that $\langle E^2\rangle = E_0^2$), `gaussian_state`,
# `phase_space(mean_E0, omega, nbar=...)` (the state of notebook 0.3 with its field map, which `fields.from_driver` of
# notebook 0.7 samples in time) and `field_fn` (a custom waveform, for two-colour drivers). A driver that cannot define
# one of them refuses with `NotImplementedError` and a reason, rather than returning a guess.

# %%
kinds = {"coherent": drivers.CoherentDriver(),
         "amplitude squeezed": drivers.AmplitudeSqueezedDriver(r=1.0, nbar=300),
         "phase squeezed": drivers.PhaseSqueezedDriver(r=1.0, nbar=300),
         "BSV, M = 1": drivers.BSVDriver(n_modes=1),
         "BSV, M = 8": drivers.BSVDriver(n_modes=8),
         "thermal": drivers.ThermalDriver(),
         "two-colour (pump-probe)": drivers.PumpProbeDriver(ratio=0.2, harmonic_of_pump=2.0),
         "heavy tail": drivers.HeavyTailDriver(exponent=1.31)}


reasons = {}


def attempt(fn, name):
    try:
        return fn()
    except NotImplementedError as exc:
        reasons.setdefault(name, str(exc))
        return "refused"


print(f"{'driver':24s} {'g2 at nbar = 50':>16s}   {'phase-space state':28s} waveform")
for name, d in kinds.items():
    g2 = attempt(lambda: f"{g2_from_pn(d.photon_distribution(50.0, 4000)):.3f}", name)
    st = attempt(lambda: (lambda s_: f"{s_.label} ({s_.n_modes} modes)")(d.phase_space(E0, omega, nbar=1e4)), name)
    wave = "custom" if d.field_fn(E0, omega, 8 * 2 * np.pi / omega) is not None else "sin^2 pulse"
    print(f"{name:24s} {g2:>16s}   {st:28s} {wave}")
print("\nfirst refusal of each driver that refused:")
for name, why in reasons.items():
    print(f"  {name}: {why}")

# %% [markdown]
# The eight drivers as cards: the parameters set here, the $g^{(2)} = \langle I^2\rangle/\langle I\rangle^2$ of each
# one's intensity law where it exists (the bright limit for BSV, which drops the photon-number $1/\bar n$), and an
# inset of each one's intensity law, quadrature ellipse or waveform; the pump-probe driver holds the coherent drive
# it is built on.

# %%
display(*(viz.draw(d) for d in kinds.values()))

# %% [markdown]
# The amplitude laws decide the ensemble. A coherent beam of $\bar n$ photons has the shot-noise relative width
# $1/(2\sqrt{\bar n})$ (the squeezed-coherent driver with $r = 0$); at the same mean intensity an amplitude-squeezed beam
# fluctuates $e^{-r}$ times less and a phase-squeezed beam $e^{r}$ times more (Even Tzur et al., Nat. Photon. 17, 501
# (2023)). Bright squeezed vacuum and thermal light have broad laws that reach several times the mean field.
# (`CoherentDriver`, which has no photon number, returns a narrow stand-in for the delta function: the ensemble
# collapses onto the mean field anyway.)

# %%
widths = {}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
near_classical = {"amplitude squeezed": kinds["amplitude squeezed"],
                  "coherent, nbar = 300": drivers.AmplitudeSqueezedDriver(r=0.0, nbar=300),
                  "phase squeezed": kinds["phase squeezed"]}
for name, d in near_classical.items():
    E, P = d.amplitude_distribution(E0)
    mean = np.trapezoid(E * P, E)
    widths[name] = np.sqrt(np.trapezoid((E - mean) ** 2 * P, E)) / E0
    a1.plot(E / E0, P * E0, label=f"{name} (rel. width {widths[name]:.4f})")
for name in ("BSV, M = 1", "BSV, M = 8", "thermal"):
    E, P = kinds[name].amplitude_distribution(E0)
    a2.plot(E / E0, P * E0, label=name)
a1.set(xlim=(0.9, 1.1), xlabel=r"field amplitude $E/E_0$", ylabel=r"$P(E)\,E_0$", title="near-classical drivers")
a2.set(xlim=(0, 3.5), ylim=(0, 2.5), xlabel=r"field amplitude $E/E_0$", title="bright fluctuating drivers")
a1.legend(fontsize=7)
a2.legend(fontsize=8)
fig.tight_layout()
print(f"relative widths: coherent {widths['coherent, nbar = 300']:.5f} (1/(2 sqrt(300)) = {1 / (2 * np.sqrt(300)):.5f}); "
      f"amplitude squeezed / coherent {widths['amplitude squeezed'] / widths['coherent, nbar = 300']:.4f} "
      f"(e^-1 = {np.exp(-1):.4f}); phase squeezed / coherent {widths['phase squeezed'] / widths['coherent, nbar = 300']:.4f} "
      f"(e = {np.e:.4f})")

# %% [markdown]
# The amplitude-squeezed driver's state at the carrier of this cell, $|\alpha|^2 = 300$ ($\alpha = \sqrt{300}$; its
# $\langle n\rangle$, 301.4, adds the $\sinh^2 1$ of the squeezing): a displaced squeezed state whose narrow axis
# lies along the amplitude.

# %%
viz.mechanism(kinds["amplitude squeezed"], "phase_space", alpha=np.sqrt(300))

# %% [markdown]
# The intensity law that eight-mode BSV gives an ensemble, a gamma law of shape $M/2 = 4$, against single-mode BSV.
# The badge reads "caution": this is the bright-limit law, which drops the $1/\bar n$ term of the photon-number
# $g^{(2)}$ (notebook 0.2, section 4).

# %%
viz.mechanism(kinds["BSV, M = 8"], "intensity_law")

# %% [markdown]
# ## 2. The media
#
# A medium turns one field amplitude into a single-shot response: `spectrum(E0, omega, ...)` and, where the model has
# them, the complex amplitude, the ionization fraction and the time-dependent dipole (`response`). The main ones:
#
# | medium | model | where it is used |
# |---|---|---|
# | `GasJet(Ip)` | Lewenstein strong-field approximation (SFA) with ADK ground-state depletion | chapters 2, 3, 5 |
# | `TDSEAtom1D`, `TDSEAtom3D` | time-dependent Schrödinger equation of one active electron | chapters 2, 10 |
# | `BlochSolid`, `SemiconductorMedium`, `SBEMedium` | intraband Bloch current; two-band and multiband Bloch equations | chapter 4 |
# | `MottInsulator`, `SSHChain` | correlated and topological model media | chapter 4 |
# | `PlasmaMirror`, `PlasmaFWM`, `PlasmaSRSqueezer` | relativistic plasmas | chapter 6 |
#
# These are compact research models built for scaling studies and driver comparisons (the module says so); the model
# hierarchy of notebook 0.10 lists their domains and their measured accuracy against higher levels. One shot of
# hydrogen ($I_p = 0.5$ a.u.) in the SFA has its plateau up to the three-step cutoff $I_p + 3.17U_p$, which grows with
# the *square* of the field; the intraband harmonics of a Bloch solid end at an order that grows *linearly* with the
# field (the Bloch frequency $aE_0$ for lattice constant $a$), the signature of solid-state HHG of Ghimire et al. (2011).
# The cell measures the solid's $-25$ dB end at four fields (a coherent drive returns the single shot).

# %%
gas = media.GasJet(Ip=0.5)
shot = gas.response(E0, omega)
Up = E0**2 / (4 * omega**2)
law = (0.5 + 3.17 * Up) / omega
print(f"GasJet: {shot['harmonics'].size} spectral points up to H{shot['harmonics'].max():.0f}; ionization fraction "
      f"{shot['ionization_fraction']:.3f}; cutoff law I_p + 3.17 U_p = H{law:.1f}")
solid = media.BlochSolid(lattice_a=8.0, bandwidth=0.15)
fields_solid = np.array([0.02, 0.03, 0.04, 0.06])
ends_solid = np.array([run_experiment(drivers.CoherentDriver(), solid, F, omega, n_samples=1)["classical_cutoff"]
                       for F in fields_solid])
slope, offset = np.polyfit(fields_solid, ends_solid, 1)
print("BlochSolid -25 dB end:", ", ".join(f"E0 = {F}: H{e:.1f}" for F, e in zip(fields_solid, ends_solid)))
print(f"linear fit: end = {offset:.2f} + {slope:.1f} E0 (largest residual "
      f"{np.abs(ends_solid - (offset + slope * fields_solid)).max():.2f} orders)")

fig, ax = plt.subplots()
h, s = shot["harmonics"], shot["spectrum"]
ax.semilogy(h, s / s.max(), lw=0.8, label="hydrogen, SFA (GasJet)")
hs, ss = solid.spectrum(0.04, omega)
ax.semilogy(hs, ss / ss.max(), lw=0.8, label="Bloch solid, E0 = 0.04 a.u.")
ax.axvline(law, color="k", ls=":", lw=1, label=r"$I_p + 3.17U_p$")
ax.set(xlim=(0, 50), ylim=(1e-12, 2), xlabel="harmonic order", ylabel="spectrum (normalized)", title="Single shots")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The mechanism behind the gas jet's cutoff, for hydrogen at the notebook's $1.5\times10^{14}$ W/cm$^2$ and 800 nm:
# an electron tunnels out, is driven away and back, and recombines with at most $I_p + 3.17U_p$. The badge reads
# "outside validity": the field is 1.05 times hydrogen's barrier-suppression field, above which the electron leaves
# over the barrier rather than through it, so the tunnelling picture and its cutoff are estimates here.

# %%
viz.mechanism(gas, "three_step", intensity_wcm2=1.5e14, omega=omega)

# %% [markdown]
# The solid's mechanism at $E_0 = 0.04$ a.u., the field of the figure above, over the 10-cycle pulse its `spectrum`
# uses: the crystal momentum $k(t) = k_0 + A(t)$ sweeps past the zone edge, and the Bloch current of the cosine band
# follows it. This model states no validity check, so the badge reads "? validity unknown".

# %%
viz.mechanism(solid, "band_transitions", E0=0.04, omega=omega, n_cycles=10)

# %% [markdown]
# ## 3. A driver and a medium: `run_experiment`
#
# `run_experiment(driver, medium, mean_E0, omega, n_samples=...)` places stratified nodes on the driver's amplitude
# law, calls the medium at each node and averages. It returns the ensemble (photon-counting) spectrum, the classical
# spectrum of the same medium at the mean field, the $-25$ dB end of each ("cutoff"), the ensemble ionization fraction,
# and a `validity` entry that says what the average reproduces for this driver. A coherent driver collapses onto its
# mean and returns the classical response: a consistency check by construction.

# %%
runs = {}
for name in ("coherent", "BSV, M = 8", "thermal", "BSV, M = 1"):
    runs[name] = run_experiment(kinds[name], gas, E0, omega, n_samples=16)
print(f"{'driver':12s} {'end, 16 nodes':>13s} {'classical end':>14s} {'ionization':>11s}   validity of the average")
for name, out in runs.items():
    print(f"{name:12s} {'H%.1f' % out['cutoff']:>13s} {'H%.1f' % out['classical_cutoff']:>14s} "
          f"{out['ionization_fraction']:11.3f}   {out['validity']['status']}")
for status in ("exact", "bright-limit"):
    notes = next(out["validity"]["notes"] for out in runs.values() if out["validity"]["status"] == status)
    print(f"  {status}: {'; '.join(notes)}")
knee = runs["coherent"]["classical_cutoff_knee"]
print(f"plateau knee of the classical spectrum H{knee:.1f}, three-step law I_p + 3.17 U_p = H{law:.1f}; the -25 dB end "
      f"lies beyond the knee")
print("the spectra's grid ends at H%.0f (set by the time step), above every end" % runs["coherent"]["harmonics"].max())

fig, ax = plt.subplots()
for name, out in runs.items():
    ax.semilogy(out["harmonics"], out["spectrum"] / out["spectrum"].max(), lw=0.8, label=f"{name}: end H{out['cutoff']:.0f}")
ax.set(xlim=(0, 105), ylim=(1e-9, 2), xlabel="harmonic order", ylabel="ensemble spectrum (normalized)",
       title="Hydrogen, 1.5e14 W/cm$^2$, 800 nm, 16 nodes: four drivers of equal mean intensity")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# One of these runs as `viz.draw` shows a result: the eight-mode BSV ensemble against the coherent drive of the same
# mean intensity, with their knees, and the weights of its 16 nodes against their intensity. The badge reads "outside
# validity" (✕): the average of squeezed light over its Husimi function holds in the bright limit, but the strongest
# of the 16 nodes reaches 2.3 times hydrogen's barrier-suppression intensity, where the strong-field approximation
# fails, and the knee rests on it.

# %%
viz.draw(runs["BSV, M = 8"])

# %% [markdown]
# The drivers with broad intensity laws push the end of the spectrum beyond the classical one: rare strong shots
# radiate beyond the cutoff of the mean field. The ends in this table come from 16 stratified nodes, the default that
# the library keeps to reproduce published numbers: enough to see the effect, not to quote a number. In the far tail
# such nodes carry no interval, and the end moves by several orders as nodes are added; notebook 0.12 shows this with
# `ensemble_convergence` and estimates the end of single-mode BSV with an unbiased estimator and its interval. A driver
# whose intensity law has no finite mean is refused outright:

# %%
try:
    run_experiment(kinds["heavy tail"], gas, E0, omega, n_samples=8)
except ValueError as exc:
    print("refused:", str(exc)[:150], "...")

# %% [markdown]
# ## 4. ... and a measurement
#
# What a spectrometer records is the emitted spectrum times the transmission of its filters, the grating efficiency
# and the detector's quantum efficiency, above a noise floor set by its dynamic range (`povm.from_spectrometer`, with
# representative curves in `SpectrometerResponse`). A 200 nm aluminium filter transmits from about 17 eV to its
# $L_{2,3}$ edge at 72.7 eV (H47 at 800 nm): the recorded end of the broad BSV spectrum stops at the filter edge, while
# an ideal spectrometer sees the source's end. (The edge of the representative filter curve is smooth over an order,
# and a 30 dB range still registers the order just above it.)

# %%
photon_ev = omega * HARTREE_EV
al_filter = from_spectrometer(photon_ev, response=SpectrometerResponse(filters=(("Al", 200.0),)), dynamic_range_db=30.0)
ideal = from_spectrometer(photon_ev, dynamic_range_db=30.0)
recorded = {}
print(f"one harmonic order = {photon_ev:.3f} eV; the Al edge at 72.7 eV is H{72.7 / photon_ev:.1f}")
for name in ("coherent", "BSV, M = 1"):
    out = runs[name]
    recorded[name] = (ideal.record(out["harmonics"], out["spectrum"])["end_order"],
                      al_filter.record(out["harmonics"], out["spectrum"])["end_order"])
    print(f"{name:12s} recorded end (30 dB range): ideal spectrometer H{recorded[name][0]:.0f}, "
          f"with 200 nm of Al H{recorded[name][1]:.0f}")

# %% [markdown]
# ## Checks
#
# The amplitude laws' normalization and squeezing ratio $e^{2r}$, the photon statistics of the drivers, the
# single-shot end near the cutoff law, the linear solid cutoff, the coherent ensemble equal to the classical response,
# the broad laws' ends beyond the coherent one, and the filter edge in the recorded end.

# %%
for name in ("coherent", "amplitude squeezed", "BSV, M = 1", "thermal"):
    E, P = kinds[name].amplitude_distribution(E0)
    assert abs(np.trapezoid(P, E) - 1) < 1e-9 and abs(np.trapezoid(E**2 * P, E) / E0**2 - 1) < 0.01, name
assert abs(widths["coherent, nbar = 300"] - 1 / (2 * np.sqrt(300))) < 1e-6
assert abs(widths["amplitude squeezed"] / widths["coherent, nbar = 300"] - np.exp(-1)) < 1e-3
assert abs(widths["phase squeezed"] / widths["coherent, nbar = 300"] - np.e) < 0.03 * np.e
assert abs(g2_from_pn(kinds["BSV, M = 8"].photon_distribution(50.0, 4000)) - 1.25) < 1e-6
assert abs(g2_from_pn(kinds["thermal"].photon_distribution(50.0, 4000)) - 2) < 1e-6
assert np.abs(ends_solid - (offset + slope * fields_solid)).max() < 0.3 and slope > 0
c = runs["coherent"]
assert np.allclose(c["spectrum"], c["classical_spectrum"]) and abs(c["cutoff"] - c["classical_cutoff"]) < 1e-9
assert abs(knee - law) < 0.1 * law and c["classical_cutoff"] > knee
assert all(runs[n]["cutoff"] > c["cutoff"] + 10 for n in ("BSV, M = 8", "thermal", "BSV, M = 1"))
assert all(runs[n]["cutoff"] < runs[n]["harmonics"].max() - 10 for n in runs)
assert runs["coherent"]["validity"]["status"] == "exact" and runs["BSV, M = 1"]["validity"]["status"] == "bright-limit"
assert abs(recorded["BSV, M = 1"][1] - 72.7 / photon_ev) <= 2 and recorded["BSV, M = 1"][1] < recorded["BSV, M = 1"][0] - 10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Drivers share one interface (`photon_distribution`, `amplitude_distribution`, `gaussian_state`, `phase_space`,
#   `field_fn`) and refuse what they cannot define.
# - Media turn one field into one response; their domains and accuracies are recorded in the model hierarchy.
# - `run_experiment` averages a medium over a driver, says whether the average is exact or a bright-limit
#   approximation, and refuses laws without finite moments; a `from_spectrometer` detector records the result.
# - Next: the scenario layer, which builds driver, medium and detector from one description and answers questions on
#   it (notebook 0.9). The physics of these spectra: chapter 2 ([Quantum high-harmonic generation](../02_quantum_hhg/README.md));
#   solids: chapter 4 ([Solids and quantum materials](../04_solids_and_quantum_materials/README.md)).
