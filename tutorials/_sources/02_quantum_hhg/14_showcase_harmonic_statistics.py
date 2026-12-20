# %% [markdown]
# This is the showcase of the research direction **the quantum state of the harmonics** (`harmonic_state`). Its question,
# `harmonic_statistics`, asks for the photon statistics of one harmonic order: the normally ordered second-order
# correlation $g^{(2)} = \langle\hat a^{\dagger2}\hat a^2\rangle/\langle\hat a^\dagger\hat a\rangle^2$ and the Mandel
# parameter. The scenario is argon driven by single-mode bright squeezed vacuum (BSV), and the harmonic is H19.
#
# The question layer (`ultrafastq.questions`) works on a `Scenario`: a driver, a target, a medium, a detector and
# conditions, each field with its source. `ask(question, scenario, ..., certify=True)` chooses a route, computes the
# answer with its uncertainty budget, checks its validity, refines one numerical parameter to certify convergence, and
# names the validation records it rests on. For this question the route is `harmonic-state-W`: the driver's Wigner function is
# sampled, each sample drives the atom classically in the strong-field approximation (SFA), and the local
# normal-ordering correction (the first Moyal term
# of notebook 2.13's expansion) turns the Wigner mixture into the normally ordered harmonic state
# (`qhhg.harmonic_state.HarmonicState`). Every harmonic then inherits the driver's intensity fluctuations.
#
# **You will learn**
# - how a preset scenario records where each of its fields comes from;
# - how to ask a certified question and read its answer: value and budget, validity diagnostics, convergence
#   certificate and evidence;
# - how much bunching H19 inherits from a BSV driver, against a coherent driver of the same mean intensity;
# - how the answer compares with the certificate the library stores for this direction.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.qhhg.harmonic_state`, `ultrafastq.viz`.

# %%
import json
import time
from importlib.resources import files

import numpy as np
import ultrafastq as uq
from ultrafastq import viz
viz.notebook()                          # viz figures display once, as PNG

print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The preset scenario
#
# `Scenario.preset("argon-bsv")` is the gas-phase scenario of the registered predictions on the quantum state of the
# harmonics, the back-action on the driver, collective effects and attosecond metrology. It is a library scenario, not a published experiment: every field is a stated assumption, and
# `preset_notes` prints its source. The driver holds $2\times10^{12}$ photons per pulse (a scenario condition), the mean
# intensity is $1.5\times10^{14}$ W/cm², below argon's saturation for the mean shot.

# %%
from ultrafastq.questions import ask
from ultrafastq.scenario import DriverSpec, Scenario, preset_notes

sc = Scenario.preset("argon-bsv")
for field, note in preset_notes("argon-bsv").items():
    print(f"{field:30s} {note}")
print("\nunstated fields that the questions need:", sc.unstated())

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: each field marked as
# its preset's notes say, with the notes that say more as numbered footnotes.

# %%
sc.draw()

# %% [markdown]
# A small helper prints a certified answer: its summary (value, uncertainty, validity, route and model), each validity
# diagnostic with its threshold, each convergence certificate with its schedule and tolerance, the classes of evidence
# the answer rests on, and its extras.

# %%
def show(a):
    """The certified answer: summary, validity diagnostics, convergence certificates, evidence and extras."""
    def fmt(x):
        return f"{x:.4g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
    print(a.summary())
    print(f"  validity verdict: {a.validity.verdict}")
    for name, (value, threshold, ok) in a.validity.diagnostics.items():
        print(f"  validity diagnostic {name}: {fmt(value)} (threshold {fmt(threshold)}) {'ok' if ok else 'FAILS'}")
    for c in a.certificates:
        print(f"  certificate {c.parameter} {list(c.schedule)} -> {[round(float(x), 4) for x in c.observable]}, "
              f"tolerance {c.tolerance:.3g}, converged: {c.converged}")
    print("  evidence:", {k: v for k, v in a.evidence["by_class"].items() if v})
    if a.extra:
        print("  extras:", {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in a.extra.items()})

# %% [markdown]
# ## 2. The certified answer
#
# The inputs are those of the stored certificate of this direction: order 19, an electron-harmonic coupling of
# $10^{-6}$, 128 Wigner samples of the driver and 120 time points per optical cycle. The coupling sets the harmonic's
# photon numbers only; $g^{(2)}$ is a ratio of moments of the harmonic state and does not depend on it. The
# certificate recomputes $g^{(2)}$ with half the samples and asks for agreement within 5 %: H19 rests on the tail of
# the driver's law, so it needs many samples (16, 32, 64 and 128 give 5.32, 6.12, 5.68 and 5.79 in the record). The
# uncertainty in the summary combines a bootstrap over the mixture's components (statistical) with the change under a
# doubled finite-difference step (numerical). It is about three times the certificate's tolerance: the steps of the
# schedule do not approach their limit monotonically, so the passing of the last step is not an error bound, and the
# value is quoted with the uncertainty of the answer. The run takes three to four minutes.

# %%
t0 = time.perf_counter()
a = ask("harmonic_statistics", sc, order=19, coupling=1e-6, n_samples=128, pts_per_cycle=120, certify=True)
runtime = time.perf_counter() - t0
show(a)
print(f"\nroute: {a.route}; model: {a.model}; computed in {runtime:.0f} s")

# %% [markdown]
# The answer explained: `viz.explain` draws the scenario's setup, the mechanism behind the question (the intensity
# ensemble of the BSV driver) and the answer itself, given and not recomputed: $g^{(2)}$ of H19 with its
# uncertainty, and under it the inputs the answer was computed at (order 19, coupling $10^{-6}$, 128 samples, 120
# points per cycle). The answer's badge reads "valid", its own verdict over its four diagnostics. The mechanism is
# the view's own eight-node ensemble at the scenario's driver, an illustration of the mechanism, not the answer's
# 128 samples; its badge reads "outside validity": the strongest of its nodes lies at 2.1 times argon's
# barrier-suppression intensity, beyond the undepleted SFA that the mechanism draws (the answer's run depletes the
# ground state, as the notes under the figure say).

# %%
explained = viz.explain(sc, answer=a)
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# The answer: H19 of BSV-driven argon is strongly bunched, $g^{(2)} \approx 5.8$, nearly twice the driver's own
# $g^{(2)} = 3$. The harmonic yield grows faster than linearly with the shot intensity, so the harmonic amplifies the
# driver's intensity fluctuations; saturation of the strongest shots (ground-state depletion by the tunnelling rate
# of Ammosov, Delone and Krainov, ADK) limits the amplification.
#
# ## 3. The comparison: a coherent driver
#
# The same atom under a coherent driver of the same mean intensity. A coherent state has a positive $P$ function, so the
# route is `harmonic-state-P` and every component is the coherent harmonic state of one classical field: there are no
# fluctuations to inherit, and $g^{(2)} = 1$ exactly.

# %%
coh = sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))
c = ask("harmonic_statistics", coh, order=19, coupling=1e-6, n_samples=8, pts_per_cycle=120)
print(c.summary())
print(f"g2(H19): BSV driver {a.value:.3f}, coherent driver {c.value:.6f}")

# %% [markdown]
# The coherent driver's answer explained in the same way: its scenario, titled as changed from the preset (its
# driver), the three-step model of a driver without intensity fluctuations, and $g^{(2)}$ of H19 = 1, the answer of
# the positive-$P$ route, with its inputs. The driver's cycles print "(default)": the 8 the scenario gives equal the
# schema's default. The mechanism's badge reads "caution": the Keldysh parameter, 0.94, is within 10 % of 1, between
# tunnelling and multiphoton ionization.

# %%
explained_coh = viz.explain(coh, answer=c)
assert explained_coh.viz_record["answer"]["value"] == float(c.value)   # the figure draws the Answer's own value
explained_coh

# %% [markdown]
# ## 4. Against the stored certificate
#
# The library stores the certified answer of every direction (`benchmarks/data/certificates/<question>.json`, from
# `docs/gen_certificates.py`, with the scenario's fingerprint and the inputs); the paper prints those numbers. The
# notebook's scenario and inputs are the stored ones, so its answer must reproduce the stored value.

# %%
stored = json.loads(files("ultrafastq.benchmarks.data").joinpath("certificates/harmonic_statistics.json").read_text())
print(f"stored: value {stored['value']:.6f}, route {stored['route']}, verdict {stored['verdict']}, "
      f"library {stored['library_version']}, scenario fingerprint {stored['scenario_fingerprint'][:12]}...")
print(f"stored certificate: {stored['certificates'][0]['parameter']} {stored['certificates'][0]['schedule']} -> "
      f"{[round(x, 4) for x in stored['certificates'][0]['observable']]}, converged {stored['certificates'][0]['converged']}")
print(f"this run: value {a.value:.6f}, fingerprint {sc.fingerprint()[:12]}...; relative difference "
      f"{abs(a.value / stored['value'] - 1):.1e}")

# %% [markdown]
# ## Checks
#
# The answer is valid and its certificate converged within its tolerance; it reproduces the stored certificate (same
# scenario fingerprint and inputs; agreement within the 5 % tolerance of the certificate, and in practice far closer);
# the route is the Wigner route; and the coherent driver gives $g^{(2)} = 1$.

# %%
assert a.validity.verdict == "valid"
assert a.certificates and all(cert.converged for cert in a.certificates)
assert all(ok for (_, _, ok) in a.validity.diagnostics.values())
assert a.route == "harmonic-state-W" and c.route == "harmonic-state-P"
assert sc.fingerprint() == stored["scenario_fingerprint"] and stored["inputs"]["n_samples"] == 128
assert abs(a.value / stored["value"] - 1) < 0.05
assert min(a.value - a.interval[0], a.interval[1] - a.value) > a.certificates[0].tolerance      # the uncertainty to quote
assert a.value > 3.0
assert abs(c.value - 1.0) < 1e-6
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - the harmonic-state direction asks what quantum state the harmonics are in. For single-mode BSV driving argon, H19 is
# bunched with
#   $g^{(2)} \approx 5.8$, certified by halving the Wigner samples; a coherent driver gives exactly 1.
# - The answer carries its route (`harmonic-state-W`), its validity diagnostics (a physical state, positive photon
#   numbers, enough components) and its evidence; it reproduces the stored certificate of the library.
# - The single-atom response is the SFA with ADK rates; propagation through a jet is the collective-emission direction
#   ([chapter 5](../05_propagation_and_decoherence/README.md)).
# - Next: the other half of the joint state, the driver conditioned on a harmonic click (the driver back-action
# direction,
#   [2.15](15_showcase_conditional_driver.ipynb)).
#   The machinery under the question is in [2.13](13_fluctuation_operator.ipynb) (the expansion and the harmonic
#   state) and [2.1](01_quantum_driven_spectra.ipynb) (the ensemble).
