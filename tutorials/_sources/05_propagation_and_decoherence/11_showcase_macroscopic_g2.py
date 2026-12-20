# %% [markdown]
# The collective-emission direction of the question layer asks about **collective and macroscopic quantum effects**:
# what survives of the quantum statistics of the light when a harmonic is radiated by a whole gas jet rather than by one
# atom. Its question, `macroscopic_harmonic_g2`, is the intensity correlation $g^{(2)}$ of one harmonic from a jet
# driven by bright squeezed vacuum (BSV), with the route of quantum phase matching
# (`propagation.quantum_phase_matching`):
#
# - every shot of the driver has its own peak intensity $I$, a node of the Gamma law of BSV;
# - a thin target at the focus sees $Iu$ across the beam profile, with area weights $du/u$, and every element radiates
#   the single-atom harmonic yield $S_q(Iu)$ of the strong-field approximation with depletion;
# - each element builds its harmonic up over the jet with the phase-matching factor $F_q(\eta)$ at its own ionization
#   $\eta(Iu)$ (neutral and plasma dispersion, absorption), so the shot radiates
#   $Y_q(I) = \sum_u w_u S_q(Iu) F_q(\eta(Iu))$, a coherent state of that mean photon number;
# - over shots, $g^{(2)} = \langle Y^2\rangle/\langle Y\rangle^2$.
#
# Two collective effects compete. The driver's fluctuation is common to every atom of the jet, so it is not diluted by
# their number (the coherence law of [5.5](05_collective_emission.ipynb) dilutes only independent fluctuations). And
# strong shots are phase-mismatched by their own free electrons, so phase matching filters the tail of the driver's law
# and lowers $g^{(2)}$. This notebook asks the question on the preset scenario of the direction, certified, and takes
# the answer apart.
#
# **You will learn**
# - how a preset scenario records the source of every field, and how `ask` answers with validity and certificates;
# - how much of the single-atom statistics survives the jet, and why;
# - how the jet's pressure and geometry move the answer, and where the route refuses.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.benchmarks.claims`,
# `ultrafastq.correlations.jet`, `ultrafastq.theory`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.questions import ask
from ultrafastq.scenario import DriverSpec, MediumSpec, Scenario, preset_notes
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The preset scenario
#
# `Scenario.preset("argon-bsv")` is the scenario of the registered predictions of the directions: argon in the
# strong-field approximation with ADK rates, driven by single-mode BSV of mean intensity $1.5\times10^{14}$ W/cm² at
# 800 nm. `preset_notes` says where every field comes from (stated by a source, assumed, or left unstated). The medium is
# unstated: the collective question takes the jet from its inputs (pressure and length of a thin target at the focus).

# %%
sc = Scenario.preset("argon-bsv")
for field, note in preset_notes("argon-bsv").items():
    print(f"{field:30s} {note}")
print("\nscenario fingerprint:", sc.fingerprint())

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: each field marked as
# its preset's notes say, with the notes as numbered footnotes; the macroscopic medium and the detector stay
# unstated, since the question takes the jet from its own inputs.

# %%
sc.draw()

# %% [markdown]
# ## 2. The certified answer
#
# `ask("macroscopic_harmonic_g2", sc, harmonic=19, pressure_bar=0.1, certify=True)` answers for the 19th harmonic of a
# 1 mm jet at 0.1 bar. The route is chosen from the scenario (a thin target at the focus), the answer carries the
# route's validity diagnostics (the operator ordering of the phase-space average and its error, the share of shots
# beyond the single-atom grid), and certification refines the numerical parameter that limits it: the shot quadrature,
# at 160, 320 and 640 nodes, against a tolerance of 0.02. These are the inputs of the stored certificate that the
# library's paper prints (`docs/gen_certificates.py`). The first call computes the single-atom grid (36 intensities),
# which takes most of the time.

# %%
def show(answer):
    """The answer: summary, validity diagnostics of the answer and of its route, certificates and evidence."""
    def fmt(x):
        return f"{x:.4g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
    print(answer.summary())
    for name, (value, threshold, ok) in answer.validity.diagnostics.items():
        print(f"  validity diagnostic  {name}: {fmt(value)} (threshold {fmt(threshold)}) {'ok' if ok else 'FAILS'}")
    if answer.route_validity is not None:
        for name, (value, threshold, ok) in answer.route_validity.diagnostics.items():
            print(f"  route validity       {name}: {fmt(value)} (threshold {fmt(threshold)}) {'ok' if ok else 'FAILS'}")
    for c in answer.certificates:
        print(f"  certificate          {c.parameter} {list(c.schedule)} -> {[round(x, 4) for x in c.observable]}, "
              f"tolerance {c.tolerance:.3g}, converged: {c.converged}")
    print("  evidence            ", {k: v for k, v in answer.evidence["by_class"].items() if v})
    print("  extras              ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in answer.extra.items()})


a = ask("macroscopic_harmonic_g2", sc, harmonic=19, pressure_bar=0.1, certify=True)
show(a)
print("route:", a.provenance["route"], "-", a.provenance["route_reason"])
print("assumption of the route:", a.route_validity.note)

# %% [markdown]
# The answer is $g^{(2)} = 4.01$, certified: the three quadratures agree within the tolerance. The evidence counts the
# checks of the validation record `collective_emission` by class (closed forms, independent codes, measurements of partners,
# and so on). The library stores the certificate of this exact call; the scenario's fingerprint ties the two together.

# %%
from ultrafastq.benchmarks.claims import load_certificate

stored = load_certificate("macroscopic_harmonic_g2")
print(f"stored certificate: value {stored['value']:.6f} (library {stored['library_version']}, route {stored['route']}, "
      f"inputs {stored['inputs']})")
print(f"this run:           value {a.value:.6f}; difference {a.value - stored['value']:+.1e}; same scenario: "
      f"{stored['scenario_fingerprint'] == a.scenario_fingerprint}")

# %% [markdown]
# The answer as `viz.explain` draws it: the scenario, the mechanism its table names for a BSV driver on an atom,
# `intensity_ensemble` (the driver's law, the view's own eight nodes and their undepleted SFA spectra: "outside
# validity" at the strongest node, which lies above argon's barrier-suppression intensity, and "caution" on the
# intensity tail, which eight nodes under-weight, $\langle I^2\rangle/\langle I\rangle^2$ = 2.43 against the law's
# 3), an illustration of the mechanism: the answer uses its own certified quadrature of 320 nodes; and the certified
# $g^{(2)} = 4.01$ with its validity: the bright-limit phase-space average and its ordering error, and no shots
# beyond the single-atom grid.

# %%
explained = viz.explain(sc, answer=a)
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# ## 3. Taking the answer apart: what the jet does to the statistics
#
# The answer's extras hold two references computed with the same shots. `g2_single_atom` puts $F = 1$: the focal
# average of the single atom, the statistics an ideal thin, dilute target would give. `g2_no_plasma` evaluates the
# phase matching at $\eta = 0$: then $F_q$ no longer depends on the shot, factors out of $\langle Y^2\rangle /
# \langle Y\rangle^2$, and $g^{(2)}$ must equal the single-atom value exactly (the route's closed-form check). The full
# answer is lower: strong shots ionize the gas, their own plasma dephases them, and phase matching cuts the tail of the
# driver's law.
#
# How many emitters radiate together, and why does their number not dilute the statistics? A 1 mm jet at 0.1 bar holds
# about $5\times10^5$ emitters per coherence cell at H19 (`correlations.jet.emitters_per_coherence_cell`). If the
# fluctuations were independent from atom to atom, the coherence law would bring $g^{(2)} - 1$ down by that factor.
# They are not: every atom sees the same shot, a pairwise correlation $c = 1$ (`theory.correlated_emitter_g2`).

# %%
from ultrafastq.correlations.jet import emitters_per_coherence_cell
from ultrafastq.theory import correlated_emitter_g2

g_single, g_noplasma, g_macro = a.extra["g2_single_atom"], a.extra["g2_no_plasma"], float(a.value)
N_c = emitters_per_coherence_cell(19, pressure_bar=0.1, length_m=1e-3)
independent = correlated_emitter_g2(g_single, int(N_c), 0.0)["g2"]
shared = correlated_emitter_g2(g_single, int(N_c), 1.0)["g2"]
print(f"single atom (focal average):      g2 = {g_single:.4f}")
print(f"jet, phase matching without plasma: g2 = {g_noplasma:.4f}  (equal to the single atom: F factors out)")
print(f"jet, full phase matching:         g2 = {g_macro:.4f}  (the plasma filters the strong shots)")
print(f"N_c = {N_c:.3g} emitters per coherence cell: independent fluctuations would give g2 = {independent:.6f}, "
      f"a shared driver keeps {shared:.4f}")

# %% [markdown]
# ## 4. Pressure and geometry
#
# More gas means more plasma per shot and a stronger filter: from 10 to 100 mbar $g^{(2)}$ falls from 4.75 to 4.01, and
# then levels off, once the strong shots are mismatched whatever the pressure. The uncertified answers at four
# pressures are fast once the grid exists. The jet's geometry enters through the second route, `focused-jet`: with a gas jet in the scenario
# (`MediumSpec("gas_jet", ...)`: pressure, length, position in units of $z_R$, waist), every shot is put through the
# focused model of straight lines across the jet (the longitudinal intensity, the Gouy and dipole phases, plasma and
# absorption; `macroscopic_bsv.focused_spectrum`), tabulated over the shots. Its extra `g2_thin_jet` is the same
# statistics for a dilute jet of $0.01 z_R$ at the centre, which must return to the thin-target, single-atom value.
# A jet of 1 mm in a 30 μm focus ($z_R$ = 3.5 mm) is not thin, and the route is chosen accordingly.

# %%
pressures = (0.01, 0.03, 0.1, 0.3)
g_p = {p: float(ask("macroscopic_harmonic_g2", sc, harmonic=19, pressure_bar=p).value) for p in pressures}
print("g2 against pressure (bar):", {p: round(v, 3) for p, v in g_p.items()})
jet_sc = sc.with_(medium=MediumSpec("gas_jet", {"pressure_mbar": 100.0, "length_mm": 1.0, "position_zR": 0.0, "waist_um": 30.0}))
f = ask("macroscopic_harmonic_g2", jet_sc, harmonic=19)
print(f.summary())
print(f"dilute thin jet at the centre: g2 = {f.extra['g2_thin_jet']:.4f}; peak ionization of the table "
      f"{f.extra['peak_ionization']:.2f}")

fig, ax = plt.subplots()
ax.semilogx(list(g_p), list(g_p.values()), "o-", label="thin target at the focus (quantum phase matching)")
ax.axhline(g_single, color="gray", ls="--", label="single atom (focal average)")
ax.plot([0.1], [f.value], "s", ms=7, label="1 mm jet in a 30 μm focus (focused jet)")
ax.set(xlabel="pressure (bar)", ylabel="$g^{(2)}$ of H19", ylim=(1, 6.5),
       title="Argon jet under single-mode BSV, 1.5e14 W/cm$^2$")
ax.legend(fontsize=9)
fig.tight_layout()

# %% [markdown]
# The filter of this focused jet as `phase_matching` draws it for a strong shot that ionizes 5 % of the jet (H19,
# 0.1 bar, 1 mm, the 30 µm focus): the Gouy term (−5.4/mm) and the plasma's (−5.3/mm) outweigh the atoms' (+4.0/mm),
# and the coherence length falls to 0.47 mm, half the jet, while the mean shot, which ionizes 0.4 % at the pulse's
# peak by the route's own ADK grid, leaves 1.9 mm. The badge reads "outside validity": above $\eta_c$ = 3.8 % no
# pressure phase-matches, so such shots drop out of the statistics. The thin-target route of section 3 has no Gouy
# term: there the plasma alone filters, from well above $\eta_c$.

# %%
viz.mechanism(name="phase_matching", q=19, gas="Ar", pressure_bar=0.1, ionization_fraction=0.05, medium_length_mm=1.0,
              w0_um=30.0)

# %% [markdown]
# The jet scenario's answer as `viz.explain` draws it: the scenario with its medium changed to the 1 mm jet in the
# 30 µm focus (its title says so; its position, $0\,z_R$, equals the schema's default and is marked so), the same
# mechanism with the same badges ("outside validity" at the strongest node), and the focused-jet route's
# $g^{(2)} = 3.52$ with its validity.

# %%
explained_jet = viz.explain(jet_sc, answer=f)
assert explained_jet.viz_record["answer"]["value"] == float(f.value)   # the figure draws the Answer's own value
explained_jet

# %% [markdown]
# ## 5. Where the question does not apply
#
# The route averages a classical response over the driver's intensity law. A coherent driver has no intensity
# fluctuations, and the question refuses it rather than returning a meaningless number.

# %%
from ultrafastq.questions.core import QuestionNotApplicable

coherent = sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))
try:
    ask("macroscopic_harmonic_g2", coherent, harmonic=19, pressure_bar=0.1)
    refused = False
except QuestionNotApplicable as err:
    refused = True
    print("refused:", err)

# %% [markdown]
# ## Checks
#
# The certified answer is valid, its certificates converged, and it reproduces the stored certificate of the same
# scenario within the certificate's tolerance; the no-plasma reference equals the single-atom value (the closed-form
# identity of the route); phase matching lowers $g^{(2)}$ below the single-atom value and more so at higher pressure;
# the dilute thin jet returns to the single-atom value within 1 %; independent emitters would have diluted the
# statistics, the shared driver does not; the coherent driver is refused.

# %%
assert a.validity.verdict == "valid" and a.route_validity.verdict == "valid"
assert a.certificates and all(c.converged for c in a.certificates)
assert stored["scenario_fingerprint"] == a.scenario_fingerprint
assert abs(a.value - stored["value"]) < stored["certificates"][0]["tolerance"]
assert abs(g_noplasma / g_single - 1) < 1e-9
assert 1.0 < g_macro < g_single and g_p[0.01] > g_p[0.1]
assert abs(f.extra["g2_thin_jet"] / g_single - 1) < 0.01 and f.route == "focused-jet"
assert independent - 1 < 1e-4 and abs(shared - g_single) < 1e-12
assert refused
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The certified answer: $g^{(2)}$ of H19 from a 1 mm argon jet at 0.1 bar under single-mode BSV is 4.01, against
#   5.89 for the single atom; the stored certificate is reproduced.
# - The driver's fluctuations are shared by the $5\times10^5$ emitters of a coherence cell, so they are not diluted;
#   the drop comes from phase matching, which filters the strong shots through their own plasma.
# - Pressure and geometry move the answer; the focused-jet route resolves the jet's length and position.
# - Related: the BSV-driven single-atom statistics (the harmonic-state direction, chapter 2,
#   [Quantum high-harmonic generation](../02_quantum_hhg/README.md)); the macroscopic pieces behind this route are
#   [5.1](01_phase_matching.ipynb), [5.2](02_harmonic_buildup.ipynb) and [5.5](05_collective_emission.ipynb).
