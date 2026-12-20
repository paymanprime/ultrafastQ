# %% [markdown]
# The solid-state direction of the library's question layer asks what bounds the harmonic spectrum of a crystal driven
# by bright
# squeezed vacuum (BSV). Two facts set the scene (`solids.clamp`, `solids.saturation`). In single shots the interband
# end grows with the field until it meets the largest band gap, a ceiling of the band structure; and the crystal breaks
# down before that, when the carriers excited by the shot reach the critical plasma density
# $n_c = \varepsilon_0 m^*\omega^2/e^2$, beyond which they screen the field and the Bloch equations no longer apply.
# Single-mode BSV, with its heavy-tailed intensity law, mixes weak shots with rare shots far beyond breakdown. The
# question `solid_clamp_share` asks: **what share of the ensemble's above-gap interband yield do the shots beyond
# breakdown carry?** If it is large, the extension a BSV-driven crystal shows comes from shots the model cannot
# describe.
#
# The question is answered by an ensemble of band-basis SBE runs of the ZnO model of notebook 4.3, with its shots
# placed by a quadrature split at the breakdown intensity, and certified by doubling the number of shots.
#
# **You will learn**
# - how a preset scenario records where each of its fields comes from, and how to complete it;
# - the breakdown verdict of a single shot (valid, marginal, breakdown) and the carrier density behind it;
# - how to ask a certified question and read its answer: value, validity, certificates, evidence;
# - the direction's point: a few per cent of the shots carry three quarters of the yield, and a multimode driver
#   changes that.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.solids.saturation`,
# `ultrafastq.solids.clamp`, `ultrafastq.benchmarks.claims`, `ultrafastq.viz`.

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
# ## 1. The preset scenario and the sources of its fields
#
# `Scenario.preset("lemieux2025")` is the experiment of Lemieux et al., Nat. Photon. 19, 767 (2025): ZnO under a pump
# perturbed by BSV. `preset_notes` says for every field whether the record states it, the library assumes it, or
# nobody states it. Most of what the question needs is unstated.

# %%
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec, preset_notes

sc = Scenario.preset("lemieux2025")
print(sc.label)
for name, note in preset_notes("lemieux2025").items():
    print(f"  {name:32s} {note}")
print("unstated:", sc.unstated())

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: the record's coherent
# pump perturbed by a seed of BSV, for which the library has no driver yet (the badge "described: not a library
# driver yet"), on ZnO with a phenomenological model (an assumption) and an unstated detector; every unstated field
# prints as a question mark, with the notes as numbered footnotes.

# %%
sc.draw()

# %% [markdown]
# ## 2. Completing the scenario
#
# `with_` states what the record leaves open: a single-mode BSV driver at 3.25 µm with eight-cycle shots, and the
# Γ-M band model of ZnO in the Bloch equations (Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I). The
# question sets the mean intensity itself, in units of the breakdown intensity, so the driver's stated mean intensity
# only completes the scenario. The fingerprint identifies the completed scenario: it is the one of the stored
# certificate.

# %%
from ultrafastq.benchmarks.claims import load_certificate

sc = sc.with_(driver=DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 1}),
              target=TargetSpec("material", "ZnO:Gamma-M", "sbe"), label="lemieux2025 completed")
stored = load_certificate("solid_clamp_share")
print("unstated after completion:", sc.unstated())
print(f"fingerprint {sc.fingerprint()[:16]}...; the stored certificate's: {stored['scenario_fingerprint'][:16]}... "
      f"(library {stored['library_version']}, {stored['created_utc'][:10]})")

# %% [markdown]
# The completed scenario as `Scenario.draw()` draws it: single-mode BSV at 3.25 µm in eight-cycle shots on the Γ-M
# band model of ZnO in the Bloch equations, the fields `with_` sets marked as set, except the values that equal the
# schema's defaults (the 8 cycles and the single mode), marked default. The crystal is bulk: the scenario models no
# film. The detector stays unstated: the question needs none.

# %%
sc.draw()

# %% [markdown]
# ## 3. Breakdown, shot by shot
#
# `single_shot_validity` gives the verdict of one shot of a given peak field: the excited fraction at the end of the
# shot against the fraction at which the carrier density reaches $n_c$ (with the conduction band's effective mass and
# the cell's density of valence states). The fraction that counts is the zone average without phenomenological
# dephasing: one line through the smallest gap overstates it, and a dephasing time of 1 fs turns virtual
# into real population (record `solids`), so the criterion averages the transverse zone (256 lines that stand for the
# gap offsets of $256\times256$ transverse momenta) with $T_2 = \infty$. The
# verdict is "valid" below $0.1\,n_c$, "marginal" up to $n_c$, "breakdown" beyond. The breakdown field of this band
# model, where the density reaches $n_c$, is 0.311 V/Å (`solids.clamp.breakdown_field`, a bisection; the question takes
# it as given to save the time).

# %%
from ultrafastq.solids import material
from ultrafastq.solids.saturation import critical_fraction, single_shot_validity

zno = material("ZnO:Gamma-M")
w = 45.5634 / 3250
crit = critical_fraction(zno, w)
print(f"critical density {crit['critical_density_cm3']:.3e} cm^-3 at {crit['wavelength_um']:.2f} um, m* = {crit['effective_mass']:.3f} m_e; "
      f"valence states {crit['states_per_cm3']:.3e} cm^-3; critical excited fraction {crit['fraction']:.3e}")
verdicts = {}
for F in (0.15, 0.25, 0.4):
    v = single_shot_validity(zno, w, F / 51.422067)
    verdicts[F] = v
    print(f"{F:.2f} V/A: excited fraction {v['excited_fraction']:.2e} = {v['ratio_to_critical']:.3f} n_c -> {v['verdict']}")

# %% [markdown]
# The band model as `band_transitions` draws it at the breakdown field, 0.311 V/Å, for an eight-cycle shot at 3.25
# µm: the electron driven from the gap at Γ reaches $k = A_0 = 0.43$ bohr$^{-1}$, nearly three quarters of the way to the
# zone edge, and its transition energy sweeps from the 3.3 eV gap to 11.1 eV. The badge reads "? validity unknown": the
# view checks no regime; the criterion above judges the shot.

# %%
viz.mechanism(zno, "band_transitions", E0=0.311 / 51.422067, omega=w, n_cycles=8)

# %% [markdown]
# ## 4. The certified answer
#
# `ask` runs the question on the completed scenario with the inputs of the stored certificate: mean intensity
# $x = 0.2$ of the breakdown intensity, 24 nodes (shots placed by a three-point Gauss-Legendre quadrature in cells on
# either side of the breakdown intensity), 48 crystal momenta, 200 steps per cycle, orders up to H20, the breakdown field
# of section 3. With `certify=True` it repeats the ensemble with twice the nodes and reports whether the share moved by
# less than the tolerance. The answer carries its validity (with the note on what limits the model), its certificates,
# and the evidence classes of the validation records behind the question.

# %%
from ultrafastq.questions import ask

inputs = dict(x=0.2, n_nodes=24, n_k=48, pts_per_cycle=200, max_order=20, breakdown_field_vpa=0.311)
a = ask("solid_clamp_share", sc, certify=True, **inputs)
print(a.summary())
print(f"validity: {a.validity.verdict}")
for name, (value, threshold, ok) in a.validity.diagnostics.items():
    print(f"  validity diagnostic {name}: {value} (threshold {threshold}) {'ok' if ok else 'FAILS'}")
print("  validity note:", a.validity.note)
for c in a.certificates:
    print(f"certificate: {c.parameter} {list(c.schedule)} -> {[round(x, 4) for x in c.observable]}, tolerance {c.tolerance}, "
          f"converged: {c.converged}")
print("evidence:", {k: n for k, n in a.evidence["by_class"].items() if n}, "from the records", a.evidence["records"])
print(f"breakdown field used: {a.extra['breakdown_field_vpa']} V/A ({a.provenance['breakdown_field']})")
stored_at = dict(zip(stored["certificates"][0]["schedule"], stored["certificates"][0]["observable"]))      # node number -> share
print(f"stored certificate at {inputs['n_nodes']} nodes: {stored_at[inputs['n_nodes']]:.7f}; this run: {a.value:.7f} "
      f"(difference {a.value - stored_at[inputs['n_nodes']]:.0e}); stored value: {stored['value']:.7f}")
print(f"the same share for the total spectra, intraband part included: share_total = {a.extra['share_total']:.2f}")

# %% [markdown]
# The answer as `viz.explain` draws it: the completed scenario under the drive the question used, single-mode BSV of
# mean intensity $0.2\,I_\mathrm{bd} = 2.57\times10^{11}$ W/cm$^2$, not the scenario's own $10^{12}$ W/cm$^2$; the
# band model's mechanism for the mean shot ($E_0$ = 0.00270 a.u.); and the
# certified share, 0.741, with its validity ("✓ valid": the bright-limit Husimi average and the zone average tested
# against the line, each within its limit). The mechanism's badge reads "? validity unknown", as in the section
# above: the view checks no regime.

# %%
explained = viz.explain(sc, answer=a)
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# The certified share is 0.7407: the shots beyond breakdown carry three quarters of the above-gap interband yield.
# Doubling the nodes moves it by 0.0011 (0.7396), well inside the tolerance of 0.01, and the run reproduces the stored
# certificate exactly. For the total spectra, intraband part included, the share is 0.72: above the gap the intraband
# emission is a small part of the yield (notebook 4.3), so the two shares are close.

# %% [markdown]
# The library's certificate policy judges the stored answer against the rule for its kind of computation (driver
# ensembles: refine the nodes) and states how many decimals the certificate supports.

# %%
from ultrafastq.benchmarks.certificate_policy import assess_question

policy = assess_question("solid_clamp_share")
print(f"certificate policy: {policy['verdict']} ({policy['method']}); supported decimals: {policy['supported_decimals']}")

# %% [markdown]
# ## 5. The point of the direction: few shots, most of the yield
#
# How many shots lie beyond breakdown? For $M$-mode BSV the intensity follows a Gamma law of shape $M/2$; at a mean of
# $0.2\,I_\mathrm{bd}$ a single mode puts $P(\chi^2_1 > 5) = \mathrm{erfc}(\sqrt{5/2}) = 2.5\,\%$ of its shots beyond
# breakdown, and four modes only 0.05 %. The certified answer says that the 2.5 % carry about three quarters of the
# above-gap interband yield. Asking the same question with a four-mode driver (same inputs, not certified here, to save
# the time) shows how the share follows the tail of the law. A coherent driver has no tail, and the question refuses it.

# %%
from scipy import stats
from scipy.special import erfc

from ultrafastq.questions import QuestionNotApplicable

sc4 = sc.with_(driver=DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 4}),
               label="lemieux2025 completed, four modes")
a4 = ask("solid_clamp_share", sc4, **inputs)
p_beyond = {M: stats.gamma.sf(1.0, M / 2, scale=0.2 * 2 / M) for M in (1, 4)}
share = {1: a.value, 4: a4.value}
for M in (1, 4):
    print(f"{M} mode(s): {100 * p_beyond[M]:.3f} % of the shots beyond breakdown carry {100 * share[M]:.1f} % of the "
          f"above-gap interband yield")
print(f"closed form for one mode: erfc(sqrt(5/2)) = {100 * erfc(np.sqrt(2.5)):.3f} %")
try:
    ask("solid_clamp_share", sc.with_(driver=DriverSpec("coherent", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0)), **inputs)
except QuestionNotApplicable as err:
    print("coherent driver refused:", err)

u = np.geomspace(1e-3, 20, 600)
fig, ax = plt.subplots()
for M, color in ((1, "C3"), (4, "C0")):
    pdf = stats.gamma.pdf(u, M / 2, scale=0.2 * 2 / M)
    ax.loglog(u, pdf, color=color, label=f"{M}-mode BSV: {100 * p_beyond[M]:.2g} % of shots carry {100 * share[M]:.0f} %")
    ax.fill_between(u[u >= 1], pdf[u >= 1], 1e-12, color=color, alpha=0.2)
ax.axvline(1.0, color="k", ls="--", lw=1)
ax.text(1.1, 3e-8, "breakdown", fontsize=8)
ax.set(xlabel=r"shot intensity / breakdown intensity", ylabel="probability density", ylim=(1e-9, 1e2),
       title=r"Intensity laws at $\langle I\rangle = 0.2\,I_\mathrm{bd}$ and the shots beyond breakdown")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The completed scenario is the certificate's (same fingerprint, nothing unstated); the certified value and both
# observables of its certificate reproduce the stored certificate (to $10^{-9}$; the certificate supports three
# decimals); the share of the total spectra lies within 0.05 of the interband share; the certificate is
# converged within its tolerance and the answer is valid; the single-shot verdicts follow the density (valid, marginal,
# breakdown with rising field); the single-mode share exceeds one half while its probability beyond breakdown follows
# the closed form; the four-mode share is smaller; the coherent driver is refused.

# %%
assert sc.unstated() == [] and sc.fingerprint() == stored["scenario_fingerprint"]
assert abs(a.value - stored_at[inputs["n_nodes"]]) < 1e-9 and stored["value"] in stored_at.values()
assert np.allclose(a.certificates[0].observable, stored["certificates"][0]["observable"], rtol=0, atol=1e-9)
assert abs(a.extra["share_total"] - a.value) < 0.05
assert all(c.converged for c in a.certificates) and a.validity.verdict == "valid"
assert abs(a.certificates[0].observable[-1] - a.certificates[0].observable[0]) < a.certificates[0].tolerance
assert policy["verdict"] == "meets the policy"
assert [verdicts[F]["verdict"] for F in (0.15, 0.25, 0.4)] == ["valid", "marginal", "breakdown"]
assert a.value > 0.5 and abs(p_beyond[1] - erfc(np.sqrt(2.5))) < 1e-12
assert a4.value < a.value
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A preset scenario records the source of each field; `with_` completes it, and the fingerprint ties the completed
#   scenario to the stored certificate.
# - `single_shot_validity` turns the zone-averaged, dephasing-free carrier density into a verdict; ZnO breaks down at
#   0.311 V/Å in this model.
# - Under single-mode BSV at a fifth of the breakdown intensity, 2.5 % of the shots lie beyond breakdown and carry three
#   quarters of the above-gap interband yield (certified by doubling the nodes). In the valid regime the solid's
#   extension under BSV comes from shots outside the model; four modes, with a shorter tail, give a smaller share.
# - The answer rests on one transverse line (k_perp = 0), whose excitation the validity note discusses; the gas-phase
#   counterpart, the electron clamp, is the showcase of [chapter 6](../06_strong_field_quantum_optics/README.md), and
#   BSV itself is the subject of [chapter 1](../01_bright_squeezed_vacuum/README.md).
