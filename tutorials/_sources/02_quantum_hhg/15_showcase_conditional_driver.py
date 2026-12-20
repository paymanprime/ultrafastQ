# %% [markdown]
# This is the showcase of the research direction **back-action on the driver** (`driver_back_action`). Its question, `conditional_driver`,
# asks: given a click of a detector on harmonic 19, how many photons does the driver carry, in units of its mean? The
# answer comes from the joint driver-harmonic mixture of `qhhg.backaction_mixture`, which keeps the driver quantum
# shot by shot. Each shot of intensity $u = I/\langle I\rangle$ carries $Nu$ driver photons; its atoms ionize (each
# taking $(I_p + 2U_p)/\omega$ photons) and emit $k_h$ photons of harmonic $q$ (each taking $q$ photons). Two effects
# compete when the driver is conditioned on a harmonic click:
#
# - the harmonic photons were **paid** for in driver photons, which lowers the driver;
# - a click is more likely in shots that emit more, so it **selects** the strong shots, which raises the driver.
#
# For a coherent driver the selection comes from its Poissonian photon-number noise and equals the fraction $p/q$ of the
# paid photons, with $p = d\ln Y_q/d\ln I$ the local yield exponent: it offsets them where the yield grows with the
# intensity ($p > 0$) and adds to them where it falls ($p < 0$). For a bright fluctuating driver such as bright
# squeezed vacuum (BSV) the selection dominates by many orders of magnitude and reverses the sign of the shift. The
# fixed-driver approximation of every other route needs the driver's depletion to stay small, which the answer checks.
#
# **You will learn**
# - how to ask the certified driver back-action question on the preset scenario and read its validity diagnostics and certificate;
# - how strongly a single harmonic click selects the shots of a BSV driver;
# - the competition of paid photons and selection for a coherent driver, and its closed form $p/q$;
# - how the answer compares with the certificate the library stores for this direction.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.qhhg.backaction_mixture`, `ultrafastq.viz`.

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
# The same library scenario as the harmonic-state direction (notebook 2.14): argon in the strong-field approximation
# (SFA) with ground-state depletion by the tunnelling rate of Ammosov, Delone and Krainov (ADK), single-mode BSV at a
# mean of $1.5\times10^{14}$ W/cm², 800 nm, eight cycles, $2\times10^{12}$ driver photons per pulse. `preset_notes`
# gives the source of every field.

# %%
from ultrafastq.questions import ask
from ultrafastq.scenario import DriverSpec, Scenario, preset_notes

sc = Scenario.preset("argon-bsv")
for field, note in preset_notes("argon-bsv").items():
    print(f"{field:30s} {note}")


def show(a):
    """The certified answer: summary, validity diagnostics, convergence certificates, evidence and extras."""
    def fmt(x):
        return f"{x:.4g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
    print(a.summary())
    print(f"  validity verdict: {a.validity.verdict}")
    for name, (value, threshold, ok) in a.validity.diagnostics.items():
        print(f"  validity diagnostic {name}: {fmt(value)} (threshold {fmt(threshold)}) {'ok' if ok else 'FAILS'}")
    for c in a.certificates:
        print(f"  certificate {c.parameter} {list(c.schedule)} -> {[round(float(x), 5) for x in c.observable]}, "
              f"tolerance {c.tolerance:.3g}, converged: {c.converged}")
    print("  evidence:", {k: v for k, v in a.evidence["by_class"].items() if v})
    if a.extra:
        print("  extras:", {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in a.extra.items()})

# %% [markdown]
# The scenario as `Scenario.draw()` draws it from its plain data, without building anything: each field marked as
# its preset's notes say, with the notes that say more as numbered footnotes.

# %%
sc.draw()

# %% [markdown]
# ## 2. The certified answer
#
# The default inputs, those of the stored certificate: harmonic 19, 100 detected photons per shot at the mean
# intensity with a detection efficiency of 10 %, $10^9$ atoms, and 1600 nodes of the mixture's quadrature over the
# driver's intensity law. The certificate refines the nodes from half to twice the default and asks for agreement within
# $5\times10^{-3}$. The validity diagnostic is the fixed-driver test: the medium must deplete the driver by less than
# 1 %.

# %%
t0 = time.perf_counter()
a = ask("conditional_driver", sc, certify=True)
runtime = time.perf_counter() - t0
show(a)
print(f"\nroute: {a.route}; model: {a.model}; computed in {runtime:.0f} s")

# %% [markdown]
# The answer explained: `viz.explain` draws the scenario's setup, the mechanism behind the question (the intensity
# ensemble of the BSV driver) and the answer itself, given and not recomputed: the driver's photon number given a
# click on H19, in units of its mean, certified to 5×10⁻³ by its node convergence (it carries no sampling interval),
# and the inputs it was computed at (H19, 100 detected photons per shot at the mean, efficiency 0.1, $10^9$ atoms,
# 1600 quadrature nodes). The answer's badge reads "valid", its own verdict over its diagnostics and the route's.
# The mechanism is the view's own eight-node ensemble, an illustration of the mechanism, not the answer's 1600
# nodes; its badge reads "outside validity": the strongest of its nodes lies at 2.1 times argon's
# barrier-suppression intensity, beyond the undepleted SFA that the mechanism draws (the answer's run depletes the
# ground state, as the notes under the figure say).

# %%
explained = viz.explain(sc, answer=a)
assert explained.viz_record["answer"]["value"] == float(a.value)   # the figure draws the Answer's own value
explained

# %% [markdown]
# A click on H19 raises the expected driver photon number to about 1.76 times its mean: the click selects the strong
# BSV shots. The paid photons, about one per click, are invisible next to a selection of $\sim 10^{12}$ photons, and the
# driver's depletion by the medium (0.4 %) leaves the fixed-driver approximation valid.
#
# ## 3. The comparison: a coherent driver
#
# A coherent driver of the same mean intensity has no shot-to-shot intensity spread beyond its shot noise. Conditioning
# matters only where a click is informative: with 100 detected photons per shot a coherent driver clicks on every shot,
# so we ask at one detected photon per shot. The paid photons now dominate, and the selection by the Poissonian
# photon-number noise offsets the fraction $p/q$ of them, with the local yield exponent $p$ read from the library's
# intensity grid. In argon's plateau, short and long trajectories interfere and the yield oscillates with intensity, so
# $p$ can be negative: a click then favours weaker components, and the selection adds to the paid photons.

# %%
coh = sc.with_(driver=DriverSpec("coherent", 1.5e14, omega_au=sc.driver.omega_au, n_cycles=8.0))
c = ask("conditional_driver", coh, detected_photons_at_mean=1.0)
paid, net = c.extra["shift_paid_photons"], c.extra["shift_photons"]
p = c.extra["local_yield_exponent"]
print(c.summary())
print(f"coherent driver: paid {paid:+.3f} photons, selection {net - paid:+.3f}, net shift {net:+.3f} photons")
print(f"local yield exponent p = {p:+.3f}: p/q = {p / 19:+.4f}; computed selection / paid = {(net - paid) / -paid:+.4f}")
print(f"BSV driver: shift {a.extra['shift_photons']:.3e} photons ({a.extra['shift_photons'] / 2e12:.3f} of the mean), "
      f"paid {a.extra['shift_paid_photons']:+.3f}")

# %% [markdown]
# The coherent driver's answer explained in the same way: its scenario, titled as changed from the preset (its
# driver), the three-step model and the conditional photon number, below its mean by the paid photons ($-11.06$)
# and, since $p < 0$ here, by the selection as well ($-1.40$): a relative shift of $-6\times10^{-12}$, which the
# axis cannot show. The mechanism's badge reads "caution": the Keldysh parameter, 0.94, is within 10 % of 1, between
# tunnelling and multiphoton ionization.

# %%
explained_coh = viz.explain(coh, answer=c)
assert explained_coh.viz_record["answer"]["value"] == float(c.value)   # the figure draws the Answer's own value
explained_coh

# %% [markdown]
# ## 4. Against the stored certificate
#
# The stored certified answer of this direction (`benchmarks/data/certificates/conditional_driver.json`) was computed
# from the same scenario fingerprint and the default inputs.

# %%
stored = json.loads(files("ultrafastq.benchmarks.data").joinpath("certificates/conditional_driver.json").read_text())
print(f"stored: value {stored['value']:.6f}, route {stored['route']}, verdict {stored['verdict']}, library {stored['library_version']}")
print(f"stored certificate: {stored['certificates'][0]['parameter']} {stored['certificates'][0]['schedule']} -> "
      f"{[round(x, 5) for x in stored['certificates'][0]['observable']]}")
print(f"this run: value {a.value:.6f}; difference {a.value - stored['value']:+.2e} (certificate tolerance "
      f"{stored['certificates'][0]['tolerance']})")

# %% [markdown]
# ## Checks
#
# The answer is valid, its fixed-driver diagnostic passes and its certificate converged; it reproduces the stored
# certificate within the certificate's tolerance (same scenario fingerprint and inputs); the click raises a BSV
# driver; and for the coherent driver the selection is the fraction $p/q$ of the paid photons.

# %%
assert a.validity.verdict == "valid"
assert a.certificates and all(cert.converged for cert in a.certificates)
assert all(ok for (_, _, ok) in a.validity.diagnostics.values()) and a.extra["fixed_driver"] == "valid"
assert sc.fingerprint() == stored["scenario_fingerprint"] and stored["inputs"] == {}
assert abs(a.value - stored["value"]) < stored["certificates"][0]["tolerance"]
assert a.value > 1.5 and a.extra["shift_photons"] > 1e11
assert paid < 0 and abs((net - paid) / -paid - p / 19) < 2e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - the driver back-action direction asks what the measurement of a harmonic does to the driver. For single-mode BSV
# driving argon, a click
#   on H19 raises the expected driver photon number to about 1.76 times its mean: selection beats the paid photons by
#   twelve orders of magnitude, and the fixed-driver approximation stays valid.
# - For a coherent driver the paid photons dominate and the selection is the fraction $p/q$ of them; at this intensity
#   the H19 yield falls with the intensity ($p \approx -2.4$), so the selection adds to the paid photons.
# - The answer reproduces the stored certificate of the library.
# - The model uses fixed-driver harmonic yields from the SFA intensity grid with ADK rates. The driver's quantum state
#   conditioned on harmonic emission (cats and their washout) is in [2.3](03_displacement_and_conditioning.ipynb)
#   and [2.4](04_cats_kittens_negativity.ipynb); the electron side of
#   back-action is in [chapter 6](../06_strong_field_quantum_optics/README.md).
