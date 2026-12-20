# %% [markdown]
# In [3.2](02_quantized_rabbitt.ipynb) the harmonics were quantum and the infrared (IR) dressing field classical.
# Here it is the other way round: the dressing field is a quantized mode $a$, and the sideband is reached by
# absorbing one of its photons after harmonic $q-1$ (matrix element $M_a$) or emitting one after harmonic $q+1$
# ($M_e$). To second order in perturbation theory, averaged over the dressing state, the sideband signal is
#
# $$S(\tau) = |M_a|^2\langle a^\dagger a\rangle + |M_e|^2\langle a a^\dagger\rangle
#  + 2\,\mathrm{Re}\!\left[M_a M_e^{*}\,\langle a^2\rangle\, e^{2i\omega\tau}\right],$$
#
# with $\langle a a^\dagger\rangle = \langle a^\dagger a\rangle + 1$: the vacuum stimulates emission but not
# absorption. The oscillation comes only from the anomalous moment $\langle a^2\rangle$, so RABBITT measures that
# moment, not the field's intensity. Its visibility and phase are
#
# $$V = \frac{2|M_a M_e\langle a^2\rangle|}{|M_a|^2\bar n + |M_e|^2(\bar n + 1)},\qquad
# \Phi = \arg\!\left(M_a M_e^{*}\langle a^2\rangle\right).$$
#
# **You will learn**
# - the visibility of coherent, thermal and squeezed-vacuum dressing, and why squeezed vacuum beats a coherent
#   field of the same mean photon number;
# - that the fringe phase follows the squeezing angle;
# - how to cross-check the closed forms against an independent Fock-space calculation (QuTiP);
# - how to ask the same question through the question layer, on a preset scenario.
#
# Library modules used: `ultrafastq.atto_interferometry.quantum_dressing`, `ultrafastq.questions`,
# `ultrafastq.scenario`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

W = 0.057                                  # dressing frequency, 800 nm (a.u.)
AU_AS = 24.188843
tau = np.linspace(0.0, 2 * np.pi / W, 241)  # one IR cycle of delay

# %% [markdown]
# The beamline of [3.2](02_quantized_rabbitt.ipynb) with a quantum dressing mode, as `viz.setup` draws it: the
# harmonics from an argon jet behind an aluminium filter, and the dressing mode (here the squeezed vacuum of one
# photon of section 1) delayed by $\tau$, meet at a beam splitter (its unused port on a beam dump) and ionize the
# target atom, modelled by `quantum_dressing_rabbitt`, into the electron spectrometer. The objects are built for the
# drawing; elements marked ° are drawn for orientation and not modelled.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.media import GasJet
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.states import GaussianState

dressing = viz.sources.state(GaussianState.squeezed_vacuum(np.arcsinh(1.0)), label="dressing mode")
target = viz.modelled("target atom", by="ultrafastq.atto_interferometry.quantum_dressing.quantum_dressing_rabbitt",
                      glyph="atom", takes=("harmonic", "quantum"), gives=("electron",))
viz.setup((viz.arm(CoherentDriver(), GasJet(Ip=0.579), viz.optics.filter("Al")),
           viz.arm(dressing, viz.optics.delay_stage(label="τ"))),
          viz.optics.beam_splitter(), target, ElectronSpectrometer())

# %% [markdown]
# ## 1. The moments of the dressing state
#
# `dressing_moments` returns $\bar n = \langle a^\dagger a\rangle$ and $\langle a^2\rangle$ for four states:
# coherent $|\alpha\rangle$ ($\langle a^2\rangle = \alpha^2$), thermal ($\langle a^2\rangle = 0$), squeezed vacuum
# $S(re^{i\theta})|0\rangle$ ($\bar n = \sinh^2 r$, $\langle a^2\rangle = -e^{i\theta}\sinh r\cosh r$) and the
# displaced squeezed state, whose moments add. `quantum_dressing_rabbitt` turns them into the sideband. At one
# photon on average (the two displaced squeezed states have $\alpha = 0.5$ and $\sinh r\cosh r = 0.5$: with
# $\theta = \pi$ the two parts of $\langle a^2\rangle$ add, with $\theta = 0$ they partly cancel):

# %%
from ultrafastq.atto_interferometry.quantum_dressing import dressing_moments, quantum_dressing_rabbitt

r1 = np.arcsinh(1.0)                                   # sinh^2 r = 1 photon
moments = {
    "coherent": dressing_moments("coherent", alpha=1.0),
    "thermal": dressing_moments("thermal", n=1.0),
    "squeezed vacuum": dressing_moments("squeezed_vacuum", r=r1, theta=0.0),
    "displaced squeezed, theta = 0": dressing_moments("displaced_squeezed", alpha=0.5, r=0.5 * r1, theta=0.0),
    "displaced squeezed, theta = pi": dressing_moments("displaced_squeezed", alpha=0.5, r=0.5 * r1, theta=np.pi),
}
traces = {}
for name, m in moments.items():
    traces[name] = quantum_dressing_rabbitt(m, tau, W)
    print(f"{name:30s} n = {m['n']:.4f}  <a^2> = {complex(m['a2']):+.4f}  visibility {traces[name]['visibility']:.4f}  "
          f"phase {traces[name]['phase']:+.4f} rad")

fig, ax = plt.subplots()
for name in ("coherent", "thermal", "squeezed vacuum"):
    ax.plot(tau * AU_AS / 1000, traces[name]["signal"], label=f"{name}, V = {traces[name]['visibility']:.3f}")
ax.set(xlabel="XUV-IR delay (fs)", ylabel="sideband signal ($|M|^2$ units)",
       title="Sideband with a one-photon dressing mode")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The mechanism as `rabbitt_paths` draws it for the squeezed vacuum of one photon ($r$ = 0.881, $\theta$ = 0, equal
# pathways): the harmonics H13-H23 and their sidebands at their photoelectron energies on argon (the view's
# ionization potential, 15.76 eV; the notebook needs none), each sideband reached by absorbing a dressing photon
# after the harmonic below or emitting one after the harmonic above, and the sideband against delay, with visibility
# $\tanh 2r$ = 0.943 and phase $\theta + \pi$. Its checks compare the visibility with the closed form of the moments
# and with the fringe of the drawn trace.

# %%
viz.mechanism(name="rabbitt_paths", omega=W, dressing="squeezed_vacuum", nbar=1.0, atomic_phase=0.0,
              pathway_ratio=1.0, squeeze_angle=0.0)

# %% [markdown]
# The dressing state itself, as `phase_space` draws it: the Wigner function of the squeezed vacuum of one photon,
# narrow along $x$ and stretched along $p$. That asymmetry is the anomalous moment
# $\langle a^2\rangle = -\sinh r\cosh r = -1.41$ which makes the fringe; a thermal state of the same $\bar n$ is
# round, with $\langle a^2\rangle = 0$ and no fringe.

# %%
viz.mechanism(name="phase_space", state="squeezed", r=r1, theta=0.0)

# %% [markdown]
# ## 2. Visibility against the dressing strength
#
# For equal pathways ($M_a = M_e$) the visibilities have closed forms:
#
# - coherent: $V = 2\bar n/(2\bar n + 1)$, the classical full visibility only for strong fields;
# - thermal: $V = 0$ at every intensity, since a thermal field has no phase;
# - squeezed vacuum: $V = 2\sqrt{\bar n(\bar n + 1)}/(2\bar n + 1) = \tanh 2r$.
#
# At the same mean photon number squeezed vacuum always has the larger anomalous moment,
# $|\langle a^2\rangle| = \sqrt{\bar n(\bar n+1)} > \bar n$, and so the larger visibility.

# %%
nbar = np.logspace(-2, 2, 41)
V = {"coherent": [], "thermal": [], "squeezed vacuum": []}
for n in nbar:
    V["coherent"].append(quantum_dressing_rabbitt(dressing_moments("coherent", alpha=np.sqrt(n)), tau, W)["visibility"])
    V["thermal"].append(quantum_dressing_rabbitt(dressing_moments("thermal", n=n), tau, W)["visibility"])
    V["squeezed vacuum"].append(quantum_dressing_rabbitt(dressing_moments("squeezed_vacuum", r=np.arcsinh(np.sqrt(n))),
                                                         tau, W)["visibility"])
V = {k: np.array(v) for k, v in V.items()}

fig, ax = plt.subplots()
for name, v in V.items():
    ax.plot(nbar, v, label=name)
ax.plot(nbar, 2 * nbar / (2 * nbar + 1), "k:", lw=1, label="$2\\bar n/(2\\bar n+1)$")
ax.plot(nbar, 2 * np.sqrt(nbar * (nbar + 1)) / (2 * nbar + 1), "k--", lw=1, label="$\\tanh 2r$")
ax.set(xscale="log", xlabel="mean photons in the dressing mode", ylabel="sideband visibility",
       title="RABBITT visibility with a quantized dressing field")
ax.legend(fontsize=8)
fig.tight_layout()
for n_show in (0.01, 1.0, 100.0):
    k = int(np.argmin(np.abs(nbar - n_show)))
    print(f"n = {nbar[k]:6.2f}: coherent {V['coherent'][k]:.4f}, squeezed vacuum {V['squeezed vacuum'][k]:.4f}")

# %% [markdown]
# ## 3. The fringe phase follows the squeezing angle
#
# For squeezed vacuum the fringe phase is $\Phi = \theta + \pi$ (mod $2\pi$): rotating the squeezing ellipse moves
# the sideband maximum by $\theta/2\omega$ in delay. Unequal pathways enter through
# $V = 2|M_aM_e\langle a^2\rangle|/(|M_a|^2\bar n + |M_e|^2(\bar n + 1))$. A strong coherent dressing loses
# visibility by the factor $2|M_aM_e|/(|M_a|^2+|M_e|^2)$, 0.8 for $M_e/M_a = 0.5$. At a few photons the emission
# pathway carries the vacuum term $\bar n + 1$, so the visibility is largest where the two pathways have equal
# rates, $|M_e/M_a|^2 = \bar n/(\bar n + 1)$: a weaker emission pathway raises it above the equal-pathway value
# (squeezed vacuum reaches 1 there), and a stronger one lowers it.

# %%
thetas = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
phases = []
fig, ax = plt.subplots()
for th in thetas:
    out = quantum_dressing_rabbitt(dressing_moments("squeezed_vacuum", r=1.0, theta=th), tau, W)
    phases.append(out["phase"])
    ax.plot(tau * AU_AS / 1000, out["signal"],
            label=f"$\\theta$ = {th / np.pi:.1f}$\\pi$: $\\Phi$ = {np.mod(out['phase'], 2 * np.pi) / np.pi:.2f}$\\pi$")
ax.set(xlabel="XUV-IR delay (fs)", ylabel="sideband signal", ylim=(0, 10.5), title="Squeezed-vacuum dressing, r = 1")
ax.legend(fontsize=8, loc="upper center", ncol=2)
fig.tight_layout()
phases = np.array(phases)

strong = quantum_dressing_rabbitt(dressing_moments("coherent", alpha=100.0), tau, W, M_a=1.0, M_e=0.5)
print(f"strong coherent dressing, M_e/M_a = 0.5: visibility {strong['visibility']:.5f} (limit 2*0.5/1.25 = 0.8)")
one_photon = dressing_moments("squeezed_vacuum", r=np.arcsinh(1.0))      # squeezed vacuum of one mean photon
few = {ratio: quantum_dressing_rabbitt(one_photon, tau, W, M_a=1.0, M_e=ratio)["visibility"]
       for ratio in (0.8, np.sqrt(0.5), 1.0, 1.25)}
print("squeezed vacuum of one photon, M_e/M_a = " + ", ".join(f"{ratio:.3f}: {v:.4f}" for ratio, v in few.items()))

# %% [markdown]
# ## 4. An independent check in Fock space
#
# QuTiP builds the three states itself in a truncated Fock space (a coherent state with $\alpha = 3$, a thermal state
# with $\bar n = 9$, squeezed vacuum with $r = 1$, $\theta = 0.7$) and evaluates the sideband operator
# $\langle B^\dagger B\rangle$ with $B = M_a e^{i\omega\tau}a + M_e e^{-i\omega\tau}a^\dagger$ directly, for equal and
# unequal pathways. The closed forms agree to the truncation error.

# %%
import qutip as qt

tau_q = np.linspace(0.0, np.pi / W, 31)
cases = (("coherent", qt.coherent_dm(60, 3.0), dressing_moments("coherent", alpha=3.0)),
         ("thermal", qt.thermal_dm(220, 9.0), dressing_moments("thermal", n=9.0)),
         ("squeezed", qt.ket2dm(qt.squeeze(80, np.exp(0.7j)) * qt.basis(80, 0)),
          dressing_moments("squeezed_vacuum", r=1.0, theta=0.7)))
worst = 0.0
for name, rho, mom in cases:
    a = qt.destroy(rho.shape[0])
    for M_e in (1.0, 0.6):
        S_qt = np.array([qt.expect((np.exp(1j * W * t) * a + M_e * np.exp(-1j * W * t) * a.dag()).dag()
                                   * (np.exp(1j * W * t) * a + M_e * np.exp(-1j * W * t) * a.dag()), rho).real for t in tau_q])
        lib = quantum_dressing_rabbitt(mom, tau_q, W, M_a=1.0, M_e=M_e)
        dev = float(np.max(np.abs(S_qt - lib["signal"])) / np.max(lib["signal"]))
        worst = max(worst, dev)
        A = np.column_stack([np.ones_like(tau_q), np.cos(2 * W * tau_q), np.sin(2 * W * tau_q)])
        c0, c2, s2 = np.linalg.lstsq(A, S_qt, rcond=None)[0]      # fitted fringe of the QuTiP signal
        print(f"{name:9s} M_e = {M_e}: visibility QuTiP {np.hypot(c2, s2) / c0:.4f}, library {lib['visibility']:.4f}; "
              f"largest deviation {dev:.1e} of the signal")

# %% [markdown]
# ## 5. The same question through the question layer
#
# The visibility is also a registered question of the attosecond-metrology direction, `rabbitt_dressing_visibility`,
# answered on a
# scenario. The preset `argon-bsv` supplies the dressing frequency (800 nm); the inputs choose the dressing
# state, its mean photon number, the squeezing angle and the pathway ratio. The answer carries its route, its
# validity and the records that support it.

# %%
from ultrafastq.questions import ask
from ultrafastq.scenario import Scenario

sc = Scenario.preset("argon-bsv")
answers = {d: ask("rabbitt_dressing_visibility", sc, dressing=d, mean_photons=1.0) for d in ("coherent", "thermal", "squeezed_vacuum")}
for d, ans in answers.items():
    print(ans.summary())
print("evidence by class:", {k: v for k, v in answers["squeezed_vacuum"].evidence["by_class"].items() if v})

# %% [markdown]
# ## Checks
#
# The closed forms (coherent $\alpha = 3$: $18/19$; thermal: 0; squeezed vacuum: $\tanh 2r$ with
# $\Phi = \theta + \pi$; unequal pathways: 0.8 in the strong coherent limit, and 1 for squeezed vacuum of one
# photon at $|M_e/M_a|^2 = 1/2$), the visibility curves of section 2, the QuTiP Fock-space signals
# within $10^{-6}$, and the question layer returning the same numbers.

# %%
assert abs(quantum_dressing_rabbitt(dressing_moments("coherent", alpha=3.0), tau, W)["visibility"] - 18 / 19) < 1e-12
assert traces["thermal"]["visibility"] == 0.0
assert abs(traces["squeezed vacuum"]["visibility"] - np.tanh(2 * r1)) < 1e-12
assert np.allclose(V["coherent"], 2 * nbar / (2 * nbar + 1), atol=1e-12)
assert np.allclose(V["squeezed vacuum"], np.tanh(2 * np.arcsinh(np.sqrt(nbar))), atol=1e-12)
assert np.all(V["squeezed vacuum"] > V["coherent"]) and np.all(V["thermal"] == 0)
assert np.allclose(np.angle(np.exp(1j * (phases - thetas - np.pi))), 0.0, atol=1e-12)
assert abs(strong["visibility"] - 0.8) < 1e-4
assert abs(few[np.sqrt(0.5)] - 1.0) < 1e-12 and few[0.8] > few[1.0] > few[1.25]
assert worst < 1e-6
assert abs(answers["coherent"].value - 2 / 3) < 1e-12 and answers["thermal"].value == 0.0
assert abs(answers["squeezed_vacuum"].value - 2 * np.sqrt(2) / 3) < 1e-12
assert all(ans.validity.verdict == "valid" for ans in answers.values())
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - With a quantized dressing mode the RABBITT sideband oscillates through $\langle a^2\rangle$; the vacuum's
#   stimulated emission keeps a weak coherent field below full visibility, $V = 2\bar n/(2\bar n + 1)$.
# - Thermal dressing gives no fringe at any intensity; squeezed vacuum gives $V = \tanh 2r$, with the fringe phase
#   locked to the squeezing angle.
# - The closed forms agree with QuTiP's Fock-space signals, and the question `rabbitt_dressing_visibility` returns
#   them on a scenario.
# - Next: measure a harmonic mode's quadratures directly, by XUV homodyne detection ([3.4](04_xuv_homodyne.ipynb)).
# - Related: scenarios and questions, [chapter 0](../00_fundamentals/README.md).
