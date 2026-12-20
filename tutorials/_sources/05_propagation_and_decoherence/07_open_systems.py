# %% [markdown]
# A quantum system coupled to a large environment (the modes of free space, a phonon bath, a detector) loses its
# coherence. When the environment forgets its own state much faster than the system evolves, the reduced density
# matrix obeys the Lindblad master equation
#
# $$\frac{d\rho}{dt} = -i[H(t), \rho] + \sum_k \left(L_k\rho L_k^\dagger - \tfrac12\{L_k^\dagger L_k, \rho\}\right),$$
#
# with the collapse operators $L_k$ carrying the rates. The condition is the Born-Markov approximation: the bath
# correlation time $\tau_\mathrm{bath}$ must be short against the system's timescale. `ultrafastq.open_systems` makes
# that condition part of the object: a `LindbladGenerator` holds a `MarkovReport`, and every evolution checks it
# first. Two-time correlations follow from the quantum regression theorem,
# $\langle A(t+\tau)B(t)\rangle = \mathrm{Tr}[A\,e^{\mathcal L\tau}(B\rho(t))]$, which gives photon statistics and
# emission spectra.
#
# The example throughout is resonance fluorescence: a two-level atom driven on resonance with Rabi frequency $\Omega$
# that decays at rate $\Gamma$, $H = \tfrac{\Omega}{2}(\sigma_+ + \sigma_-)$ and $L = \sqrt\Gamma\,\sigma_-$. It has
# closed forms for everything we compute, and QuTiP gives an independent route.
#
# **You will learn**
# - how to build a generator with its Markov evidence, and what happens when the evidence fails;
# - the superoperator (exact) and Monte-Carlo trajectory (sampled) evolutions, against each other and against QuTiP;
# - antibunching and the Mollow triplet from the regression theorem;
# - dissipative state preparation: a generator whose steady state is any pure state you choose.
#
# Library modules used: `ultrafastq.open_systems` (`generators`, `evolve`, `correlations`), `ultrafastq.capability`, `ultrafastq.viz`;
# QuTiP for the comparison.

# %%
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import ultrafastq as uq
from ultrafastq.capability import RegimeViolation
from ultrafastq.open_systems import (LindbladGenerator, MarkovReport, decay, dissipative_preparation, emission_spectrum,
                                     evolve, evolve_superoperator, evolve_trajectories, g2_tau)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. A generator with its Markov evidence
#
# The basis is $(|g\rangle, |e\rangle)$, so $\sigma_- = |g\rangle\langle e|$. `decay(rate, lowering)` scales a collapse
# operator by $\sqrt{\text{rate}}$. `MarkovReport.from_bath(correlation_time, system_timescale)` compares the two times
# (threshold 0.1 by default); here a bath that forgets in $10^{-3}/\Gamma$ against the system's $1/\Gamma$. The steady
# state of the generator (the null vector of its superoperator) has the closed-form excited population
# $\rho_{ee} = s/[2(1+s)]$ with the saturation parameter $s = 2\Omega^2/\Gamma^2$.

# %%
Gamma, Omega = 1.0, 3.0
sm = np.array([[0, 1], [0, 0]], complex)                 # sigma_- in the basis (g, e)
H = 0.5 * Omega * (sm + sm.conj().T)
report = MarkovReport.from_bath(1e-3, 1.0 / Gamma)
gen = LindbladGenerator(H, (decay(Gamma, sm),), markov=report)
print(report.note, "-> valid:", report.valid)
rho_ss = gen.steady_state()
s_par = 2 * Omega**2 / Gamma**2
print(f"steady state: rho_ee = {rho_ss[1, 1].real:.10f}, closed form s/(2(1+s)) = {s_par / (2 * (1 + s_par)):.10f}")

# %% [markdown]
# The generator of this section as `lindblad_channels` draws it, in the eigenbasis of $H = \Omega\sigma_x/2$: the
# dressed states at $\pm\Omega/2 = \pm1.5\,\Gamma$, between which the decay $\sqrt\Gamma\sigma_-$ moves population
# at $\Gamma/4$ each way and dephases them at $\Gamma/2$; their populations relax from the top dressed state to one
# half each. (In the bare basis the steady state holds $\rho_{ee} = 0.474$, printed above.) Its checks: the report's
# Markov ratio, $10^{-3}$, and its spectral flatness, not supplied, so a flat bath is assumed (the badge's "!").

# %%
viz.mechanism(gen, "lindblad_channels")

# %% [markdown]
# The report as `viz.draw` draws a `MarkovReport`: the bath's correlation time against the system's timescale,
# $10^{-3}$ against the limit 0.1 (✓ for that check). Its spectral flatness is not supplied, so a flat (white) bath is
# assumed, as its note says, and the badge reads "! flat bath assumed": an assumption is not a passed check.

# %%
viz.draw(report)

# %% [markdown]
# ## 2. Superoperator, trajectories and QuTiP
#
# `evolve_superoperator` propagates $\rho$ with the dense exponential $e^{\mathcal L\Delta t}$ (the reference).
# `evolve_trajectories` unravels the same generator into Monte-Carlo wave functions: each step is a first-order
# jump/no-jump split, the trajectories are members of the library's generalized ensemble, and the result carries the
# standard error of every mean. The first-order split adds a bias of order $\Gamma\Delta t$ (documented in the function);
# with $\Delta t = 0.025/\Gamma$ it stays below the sampling error of 400 trajectories. `evolve(..., backend="auto")`
# picks the superoperator for small systems. QuTiP's `mesolve` is the independent route.

# %%
t = np.linspace(0.0, 10.0, 401)
P_e = np.diag([0.0, 1.0]).astype(complex)
exact = evolve_superoperator(gen, np.diag([1.0, 0.0]).astype(complex), t, observables={"pe": P_e})
traj = evolve_trajectories(gen, np.array([1.0, 0.0], complex), t, n_trajectories=400, observables={"pe": P_e}, seed=11)
auto = evolve(gen, np.array([1.0, 0.0], complex), t, observables={"pe": P_e})
ref = qt.mesolve(qt.Qobj(H), qt.Qobj(np.diag([1.0, 0.0]).astype(complex)), t, c_ops=[qt.Qobj(decay(Gamma, sm))],
                 e_ops=[qt.Qobj(P_e)])
pe_exact, pe_traj = exact.expect["pe"].real, traj.expect["pe"].real
se = traj.sampling_error["standard_error"]["pe"].real
late = t > 0.5                                           # before the first jumps all trajectories coincide (s.e. ~ 0)
pulls = np.abs(pe_traj - pe_exact)[late] / se[late]
print(f"backend chosen by evolve(): {auto.backend}; trajectories: {traj.n_trajectories}")
print(f"superoperator against QuTiP: max |difference| = {np.max(np.abs(pe_exact - np.asarray(ref.expect[0]))):.1e}")
print(f"trajectories against the superoperator: {np.mean(pulls < 2):.0%} of the times within 2 standard errors, "
      f"{np.mean(pulls < 3):.0%} within 3; mean |difference| {np.mean(np.abs(pe_traj - pe_exact)):.3f}")
fig, ax = plt.subplots()
ax.fill_between(t, pe_traj - 2 * se, pe_traj + 2 * se, alpha=0.3, label="trajectories (400), $\\pm 2$ s.e.")
ax.plot(t, pe_exact, "k", lw=1.5, label="superoperator")
ax.plot(t[::16], np.asarray(ref.expect[0])[::16], "o", ms=3, label="QuTiP mesolve")
ax.axhline(s_par / (2 * (1 + s_par)), color="gray", ls=":", label="steady state")
ax.set(xlabel="$\\Gamma t$", ylabel="excited population", title=f"Driven two-level atom, $\\Omega = {Omega:g}\\Gamma$")
ax.legend(fontsize=9)
fig.tight_layout()

# %% [markdown]
# The 400 trajectories as `viz.draw` draws their `OpenResult`: the excited population with its sampling error as a
# band, 0.4725 at $\Gamma t$ = 10 against the steady 0.474. The badge reads "? no validity statement": the result
# states none; its generator's Markov evidence is the report above.

# %%
viz.draw(traj)

# %% [markdown]
# ## 3. When the Markov evidence fails, the library refuses
#
# The same Hamiltonian and decay, with a bath whose correlation time is half the system's timescale, violate the
# Born-Markov condition. The generator still exists, but no evolution runs on it: the library raises
# `capability.RegimeViolation` with the evidence, instead of returning a Markovian answer outside its domain.

# %%
slow_bath = LindbladGenerator(H, (decay(Gamma, sm),), markov=MarkovReport.from_bath(0.5, 1.0 / Gamma))
try:
    evolve_superoperator(slow_bath, np.diag([1.0, 0.0]).astype(complex), t)
    refused = False
except RegimeViolation as err:
    refused = True
    print("refused:", err)
print("a generator without a bath model is declared, not checked:", MarkovReport.unchecked().note)

# %% [markdown]
# The slow bath's report as `viz.draw` draws it: a correlation time of half the system's timescale, 0.5 against the
# limit 0.1, outside validity (×), the reason the evolution above was refused.

# %%
viz.draw(slow_bath.markov)

# %% [markdown]
# ## 4. Antibunching from the regression theorem
#
# `g2_tau(gen, rho, lowering, t, taus)` computes $g^{(2)}(\tau) = \langle a^\dagger(t)a^\dagger(t+\tau)a(t+\tau)a(t)\rangle /
# [\langle a^\dagger a\rangle(t)\,\langle a^\dagger a\rangle(t+\tau)]$ by the regression theorem. A two-level atom
# cannot emit two photons at once, so $g^{(2)}(0) = 0$; on resonance in the steady state
#
# $$g^{(2)}(\tau) = 1 - e^{-3\Gamma\tau/4}\left[\cos\mu\tau + \frac{3\Gamma}{4\mu}\sin\mu\tau\right], \qquad
#   \mu = \sqrt{\Omega^2 - \Gamma^2/16}.$$

# %%
taus = np.linspace(0.0, 8.0, 161)
g2 = g2_tau(gen, rho_ss, sm, 0.0, taus)
mu = np.sqrt(Omega**2 - Gamma**2 / 16)
g2_closed = 1 - np.exp(-3 * Gamma * taus / 4) * (np.cos(mu * taus) + 3 * Gamma / (4 * mu) * np.sin(mu * taus))
fig, ax = plt.subplots()
ax.plot(taus, g2, label="regression theorem")
ax.plot(taus[::6], g2_closed[::6], "k.", label="closed form")
ax.axhline(1.0, color="gray", lw=0.8)
ax.set(xlabel="$\\Gamma\\tau$", ylabel="$g^{(2)}(\\tau)$", title="Resonance fluorescence: antibunching")
ax.legend()
fig.tight_layout()
print(f"g2(0) = {g2[0]:.2e}; max |g2 - closed form| = {np.max(np.abs(g2 - g2_closed)):.1e}")

# %% [markdown]
# ## 5. The Mollow triplet
#
# `emission_spectrum` is the Wiener-Khinchin transform of the connected correlation
# $\langle\delta\sigma_+(\tau)\delta\sigma_-(0)\rangle$, the incoherent spectrum (the elastic line, which does not decay,
# is subtracted). A strong resonant drive splits it into the Mollow triplet: a central line and two sidebands near
# $\pm\Omega$, with heights tending to 1:3:1. Two independent checks: QuTiP's `spectrum` on the same generator, and
# the sum rule $\int S\,d\omega/2\pi = \langle\sigma_+\sigma_-\rangle - |\langle\sigma_-\rangle|^2$.

# %%
from scipy.signal import find_peaks

tau_s = np.linspace(0.0, 60.0, 3001)
om = np.linspace(-8.0, 8.0, 801)
S = emission_spectrum(gen, rho_ss, sm, 0.0, tau_s, om)
S_qt = qt.spectrum(qt.Qobj(H), om, [qt.Qobj(decay(Gamma, sm))], qt.Qobj(sm).dag(), qt.Qobj(sm))
peaks, _ = find_peaks(S)
fig, ax = plt.subplots()
ax.plot(om, S, label="regression theorem (ultrafastq)")
ax.plot(om[::12], S_qt[::12], "k.", ms=4, label="QuTiP spectrum")
ax.set(xlabel="$(\\omega - \\omega_0)/\\Gamma$", ylabel="$S(\\omega)$", title=f"Mollow triplet, $\\Omega = {Omega:g}\\Gamma$")
ax.legend()
fig.tight_layout()
incoherent = rho_ss[1, 1].real - abs(rho_ss[0, 1]) ** 2
sum_rule = np.trapezoid(S, om) / (2 * np.pi)
print(f"peaks at {np.round(om[peaks], 2)}; heights {np.round(S[peaks] / S[peaks].min(), 3)} (relative)")
print(f"largest difference from QuTiP: {np.max(np.abs(S - S_qt)) / S.max():.1e} of the peak")
print(f"sum rule: {sum_rule:.4f} against {incoherent:.4f} (the window of +-8 Gamma misses the far tails)")

# %% [markdown]
# The sidebands sit slightly inside $\pm\Omega$ because the tails of the three lines overlap at $\Omega = 3\Gamma$; their
# heights are already within 1 % of the strong-drive ratio 1:3:1.
#
# ## 6. Dissipative state preparation
#
# Dissipation can also prepare a state. `dissipative_preparation(target, rate=...)` builds jump operators
# $L_k = \sqrt\gamma\,|\psi\rangle\langle\phi_k|$ from every state $\phi_k$ orthogonal to the target $|\psi\rangle$
# (Poyatos, Cirac and Zoller 1996; Verstraete, Wolf and Cirac 2009): every other state is pumped into the target, which
# is then the unique steady state. The fidelity relaxes as $1 - e^{-\gamma t}$ times the initial infidelity.

# %%
psi = np.array([1.0, 1j, 0.5, -0.3], complex)
psi /= np.linalg.norm(psi)
prep = dissipative_preparation(psi, rate=1.0)
rho_target = prep.steady_state()
fid_ss = float(np.real(psi.conj() @ rho_target @ psi))
start = np.zeros(4, complex)
start[3] = 1.0
tt = np.linspace(0.0, 6.0, 61)
run = evolve_superoperator(prep, np.outer(start, start.conj()), tt, observables={"F": np.outer(psi, psi.conj())})
F0 = abs(psi[3]) ** 2
fid_closed = 1 - (1 - F0) * np.exp(-tt)
print(f"steady-state fidelity {fid_ss:.12f}; relaxation against 1 - (1 - F0) e^(-t): "
      f"{np.max(np.abs(run.expect['F'].real - fid_closed)):.1e}")

# %% [markdown]
# The preparation as `lindblad_channels` draws it: $H = 0$, so its four levels are degenerate and drawn apart; the
# jump operators $\sqrt\gamma\,|\psi\rangle\langle\phi_k|$ connect every pair of basis states, and the populations
# relax from $|3\rangle$ to the target's, $|\psi_i|^2$ = 0.427, 0.427, 0.107 and 0.038. The badge reads "? validity
# unknown": this generator has no bath model, so the Markov condition is assumed, not checked.

# %%
viz.mechanism(prep, "lindblad_channels")

# %% [markdown]
# The preparation run as `viz.draw` draws its `OpenResult`: the fidelity to the target relaxing from
# $|\psi_3|^2 = 0.038$ as $1 - (1 - F_0)e^{-\gamma t}$, 0.9976 at $\gamma t$ = 6. The badge reads "? no validity
# statement".

# %%
viz.draw(run)

# %% [markdown]
# ## Checks
#
# The steady state against its closed form; the superoperator against QuTiP; the trajectories within their sampling
# error; the refusal outside the Markov domain; $g^{(2)}(0) = 0$ and the closed form of $g^{(2)}(\tau)$; the Mollow
# spectrum against QuTiP, its 1:3:1 heights and its sum rule; the dissipative preparation.

# %%
assert abs(rho_ss[1, 1].real - s_par / (2 * (1 + s_par))) < 1e-12
assert np.max(np.abs(pe_exact - np.asarray(ref.expect[0]))) < 1e-5
assert np.mean(pulls < 3) > 0.95 and np.mean(np.abs(pe_traj - pe_exact)) < 0.03
assert refused and auto.backend == "superoperator"
assert abs(g2[0]) < 1e-12 and np.max(np.abs(g2 - g2_closed)) < 1e-9
assert len(peaks) == 3 and np.max(np.abs(S - S_qt)) < 1e-6 * S.max()
heights = S[peaks] / S[peaks].min()
assert abs(heights[1] - 3.0) < 0.05 and abs(heights[0] - heights[2]) < 1e-9
assert abs(sum_rule / incoherent - 1) < 0.01
assert abs(fid_ss - 1) < 1e-10 and np.max(np.abs(run.expect["F"].real - fid_closed)) < 1e-10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A `LindbladGenerator` carries its Born-Markov evidence; evolutions refuse to run when it fails.
# - The superoperator is the reference; trajectories sample the same dynamics with standard errors; QuTiP agrees.
# - The regression theorem gives two-time correlations: antibunching and the Mollow triplet of resonance fluorescence.
# - Dissipation prepares states: any pure state is the steady state of a suitable generator.
# - The same regression route turns a dissipative emitter into a source of the cumulant ladder
#   (`sources.lindblad_source`, flagged `born_markov`). Next: decoherence of cat states and lossy harmonic buildup in
#   QuTiP ([5.8](08_qutip_decoherence.ipynb)); detector dynamics (dead time, afterpulsing) are in chapter 7
#   ([Detection, inference and evidence](../07_detection_inference_evidence/README.md)).
