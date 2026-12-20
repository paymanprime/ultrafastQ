# %% [markdown]
# An electron that leaves the atom takes photons from the driver and radiates into it while it moves. After the pulse
# the electron and the light are therefore one quantum state, $|\Psi\rangle = \sum_p c(p)\,|p\rangle\otimes|\alpha +
# \delta(p)\rangle$: each final momentum $p$ is correlated with its own coherent state of the driving mode (Rivera-Dean,
# Stammer, Maxwell, Lamprou, Tzallas, Lewenstein and Ciappina, PRA 106, 063705 (2022)). How large is that
# entanglement, how could one witness it, and what other traces does a quantum driver leave in ionization? This
# notebook goes through the library's answers, which are closed-form models with checks of their limits.
#
# **You will learn**
# - how the entanglement entropy follows from the light displacements, and why a strong classical driver carries
#   almost none of it;
# - how large the coupling is in a real focus, what an EPR witness needs and how many events it costs;
# - the phase side of BSV-driven ionization (asymmetries, Autler-Townes splittings, photon erasure), from recent
#   preprints, and how a measured boost is read as a statement about the driver's statistics, and when it cannot be.
#
# Library modules used: `ultrafastq.strong_field.ati_light_entanglement`, `ultrafastq.strong_field.entanglement_witness`,
# `ultrafastq.strong_field.bsv_ionization` (through `ultrafastq.strong_field`), `ultrafastq.viz`.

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
# The measurement that the EPR witness of section 3 assumes, as a setup. This is a notebook of closed-form models,
# and the setup draws the experiment they stand for: a coherent driver (800 nm and $1.5\times10^{14}$ W/cm², the
# shot budget of section 3) ionizes an atom; the electron goes to an electron detector, and the driving mode,
# entangled with it, to a homodyne detector of its quadratures. The atom stands for `coupled_covariance`, the joint
# Gaussian state of the electron and the light, and the homodyne for `epr_witness`, which infers each party's
# variances from the other's. The electron spectrometer records the electron's momentum $p_e$ only: the position
# $x_e$ that the EPR-Reid witness of section 3 also needs is not drawn.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

atom = viz.modelled("atom", by="ultrafastq.strong_field.entanglement_witness.coupled_covariance", glyph="atom",
                    takes=("driver",), gives=("electron", "quantum"), outputs=2, split=(("electron",), ("quantum",)),
                    coupling="κ = √(2π/ω³V)")
hom = viz.modelled("homodyne", by="ultrafastq.strong_field.entanglement_witness.epr_witness",
                   glyph="balanced_homodyne", takes=("quantum",), gives=("signal",), quadratures="X_L, P_L")
viz.setup(CoherentDriver(), atom, [ElectronSpectrometer(), hom],
          run={"E0": intensity_wcm2_to_E0_au(1.5e14), "omega": wavelength_nm_to_omega_au(800.0)})

# %% [markdown]
# ## 1. The entropy of the light after ionization
#
# Because the joint state is pure, its entanglement is the entropy of the reduced state of the light, a mixture of
# the coherent states $|\alpha + \delta(p)\rangle$ with weights $|c(p)|^2$; its eigenvalues are those of the Gram
# matrix $\sqrt{w_iw_j}\langle\alpha + \delta_i|\alpha + \delta_j\rangle$ (`entanglement_entropy`). The displacement
# has two parts (`light_displacements`): the photons the electron took, $n(p) = (p^2/2 + I_p + U_p)/\omega$
# (`absorbed_photons`), shift a strong coherent state by about $-n(p)/2|\alpha|$; the electron's current adds
# $i\kappa p$, odd in the direction of emission. Here the momentum distribution is a Gaussian of unit width
# (`ati_weights`) on 41 momenta.

# %%
from ultrafastq.strong_field.ati_light_entanglement import absorbed_photons, ati_weights, entanglement_entropy
from ultrafastq.strong_field.ati_light_entanglement import light_displacements, two_direction_entropy

p = np.linspace(-2, 2, 41)
w = ati_weights(p)
S_energy = {amp: entanglement_entropy(w, light_displacements(p, amp))["entropy"] for amp in (1e2, 1e3, 1e4)}
print("photon absorption only, entropy (nats) for |alpha| =", {f"{a:.0e}": f"{s:.2e}" for a, s in S_energy.items()})
kappas = np.array([0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0])
S_current = np.array([entanglement_entropy(w, light_displacements(p, 1e2, current_coupling=k))["entropy"] for k in kappas])
S_current_big = entanglement_entropy(w, light_displacements(p, 1e4, current_coupling=0.3))["entropy"]
print("with the current coupling kappa =", dict(zip(kappas.tolist(), np.round(S_current, 4).tolist())))
print(f"kappa = 0.3 with |alpha| = 1e4: {S_current_big:.4f} nats (independent of the driver's amplitude)")
print(f"photons taken by an electron of p = 0 and p = 1 a.u. (Ip = Up = 0.5, 800 nm): {absorbed_photons(np.array([0.0, 1.0]))}")

# %% [markdown]
# The energy part fades as the driver grows: a bright classical driver hardly notices one electron. The current part
# does not depend on $|\alpha|$ and grows with $\kappa$. For electrons sent forward and backward with weights $w_\pm$,
# the light ends in one of two coherent states, an effective qubit (`two_direction_entropy`, closed form): its entropy
# reaches $\ln 2$ for balanced emission into distinguishable states, and the binary entropy of the split otherwise.

# %%
S_qubit = {wf: two_direction_entropy(wf, 3j, -3j) for wf in (0.5, 0.8, 0.95)}
S_gram = {wf: entanglement_entropy([wf, 1 - wf], [3j, -3j])["entropy"] for wf in S_qubit}
for wf in S_qubit:
    h = -(wf * np.log(wf) + (1 - wf) * np.log(1 - wf))
    print(f"w_forward = {wf}: closed form {S_qubit[wf]:.6f}, Gram matrix {S_gram[wf]:.6f}, binary entropy {h:.6f}")

fig, ax = plt.subplots()
ax.plot(kappas, S_current, "o-", label="Gaussian momentum distribution, $|\\alpha| = 100$")
ax.axhline(np.log(2), ls=":", color="k", label="ln 2 (balanced two-direction qubit)")
ax.set(xlabel="current coupling $\\kappa$", ylabel="entanglement entropy (nats)", title="electron-light entanglement after ATI")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. How large is the coupling in a real focus?
#
# The current coupling of one mode of volume $V$ is $\kappa = \sqrt{2\pi/\omega^3 V}$ (atomic units).
# `physical_entanglement(mode_edge_m)` evaluates it for a cubic mode of the given edge at 800 nm with a 10 µJ pulse,
# for one electron of momentum 1 a.u. and for many electrons.

# %%
from ultrafastq.strong_field.ati_light_entanglement import physical_entanglement

phys = {edge: physical_entanglement(edge) for edge in (10e-6, 10e-9, 1.7e-9)}
for edge, r in phys.items():
    print(f"mode edge {edge * 1e9:8.1f} nm: kappa = {r['kappa']:.2e}, one electron leaves {r['entropy_one_electron']:.2e} nats "
          f"(bound ln 2 = {r['bound']:.3f})")
many = physical_entanglement(10e-6, electrons=1e9)
print(f"10 um focus, 1e9 electrons in the same mode: {many['entropy_many_electrons']:.3f} nats")

# %% [markdown]
# In a free-space focus one electron leaves $10^{-10}$ nats; only a nanometre-scale mode (a plasmonic gap, a
# nanotip) brings it near $\ln 2$, and a billion electrons in one focus bring it to a few hundredths of a nat.
#
# ## 3. Witnessing it, and what it costs
#
# The current coupling is a quantum non-demolition interaction, $U = \exp(i s\,p_e X_L)$ with $s = \sqrt2\kappa$: it
# shifts the light's quadrature $P_L$ by $s\,p_e$ and the electron's position by $-s X_L$. For a Gaussian electron
# packet and a coherent driver the joint state is Gaussian (`coupled_covariance`), and the PPT criterion decides
# (`ppt_eigenvalue`: entangled when the least symplectic eigenvalue of the partial transpose is below 1/2). Measuring
# the electron's momentum alone witnesses nothing: every joint statistic of $p_e$ with any measurement of the light is
# reproduced by a separable state (`momentum_resolved_statistics`). The EPR-Reid witness needs the electron's position
# too: the inferred variances satisfy $\mathrm{Var}(p_e|P_L)\,\mathrm{Var}(x_e|X_L) < 1/4$, with the product
# $(1/4)/(1 + 4\kappa^2N_e\sigma_p^2)$ for $N_e$ electrons of a minimum-uncertainty packet (`epr_witness`), and
# `event_budget` gives the number of shots that certifies it at $k$ standard errors.

# %%
from ultrafastq.strong_field.entanglement_witness import coupled_covariance, driver_averaged_budget, epr_witness
from ultrafastq.strong_field.entanglement_witness import event_budget, momentum_resolved_statistics, ppt_eigenvalue

nus = {k: ppt_eigenvalue(coupled_covariance(k, 0.5, 1.0)) for k in (0.0, 1e-4, 0.05, 0.3)}
print("least PT symplectic eigenvalue (entangled below 1/2):", {k: round(v, 10) for k, v in nus.items()})
st = momentum_resolved_statistics(p[::5], np.exp(-p[::5] ** 2 / 2) * np.exp(0.4j * p[::5]), 0.3, np.linspace(-8, 8, 801))
print(f"momentum with any light quadrature: entangled and dephased states differ by {st['max_difference_momentum']:.1e}; "
      f"in a superposition basis by {st['max_difference_superposition']:.1e}")
cases = {"one electron, kappa 1e-4": (1e-4, 1.0), "1e6 electrons, kappa 1e-4": (1e-4, 1e6), "one electron, kappa 0.2": (0.2, 1.0)}
epr = {}
for name, (k, ne) in cases.items():
    epr[name] = epr_witness(k, 1.0, n_electrons=ne)
    print(f"{name:26s}: EPR product {epr[name]['product']:.10f} (closed form {epr[name]['closed_form']:.10f}), "
          f"shots for 3 standard errors {event_budget(epr[name]['product'], 3.0):.2e}")

# %% [markdown]
# One electron in a wavelength-sized mode would need $10^{16}$ events; a million electrons per shot, coupled through
# their total momentum, bring the budget to about $2\times10^4$ shots. Over a fluctuating driver the shots differ in
# their electron numbers; with a convex ionization law, single-mode BSV ionizes more on average than a coherent driver
# of the same mean intensity and needs fewer shots (`driver_averaged_budget`, $10^9$ atoms, $1.5\times10^{14}$ W/cm²).

# %%
def eta(intensity_wcm2):
    """An illustrative convex ionization probability per atom and shot."""
    return 1.0 - np.exp(-(np.asarray(intensity_wcm2, float) / 3e14) ** 6)


budget = driver_averaged_budget(eta, kappa=1e-4, sigma_p=1.0, n_atoms=1e9, mean_intensity_wcm2=1.5e14)
print(f"shots needed: BSV {budget['bsv_shots']:.0f}, coherent {budget['coherent_shots']:.0f} "
      f"(mean electrons per shot {budget['bsv_mean_electrons']:.2e} and {budget['coherent_electrons']:.2e})")

# %% [markdown]
# ## 4. The phase side of BSV-driven ionization (preprints)
#
# In the bright limit a BSV driver acts on the electron as the classical field of one conserved quadrature, with the
# vacuum's Gaussian weight (`qhhg.bsv_driven_tls`). Three consequences that the library implements after recent
# preprints (registered as such in `ultrafastq.provenance`):
#
# - **Asymmetries** (Singh, Rook, Rivera-Dean and Figueira de Morisson Faria, arXiv:2604.12646): anything odd in the
#   field averages to zero under BSV alone; a coherent second colour restores a phase reference, and the asymmetry of a
#   steep tunnelling law then exceeds that of a classical field of the same rms amplitude (`asymmetry_under_bsv`).
# - **Autler-Townes splitting** (Zhang et al., arXiv:2606.07324): the splitting $\sqrt2\Omega_R|p|$ is half-normal
#   under BSV, rms $\Omega_R$ but peaked at zero; conditioned on the ATI order $n$ its mean grows as
#   $\sqrt2\Omega_R\Gamma(n+1)/\Gamma(n+\tfrac12)$ and its rms as $\Omega_R\sqrt{2n+1}$ (`autler_townes_bsv`).
# - **Photon erasure** (Rivera-Dean et al., arXiv:2605.31160): the photons an electron takes act on the BSV mode as
#   photon subtraction, which turns squeezed vacuum into a state close to an odd cat (`ati_photon_erasure`).

# %%
from ultrafastq.strong_field import ati_photon_erasure, asymmetry_under_bsv, autler_townes_bsv

a_alone = asymmetry_under_bsv(np.tanh, 2.0)
a_ref = asymmetry_under_bsv(np.tanh, 2.0, reference_amplitude=1.0)
print(f"asymmetry of tanh(E): BSV alone {a_alone['asymmetry']:.1e}; with a coherent second colour {a_ref['asymmetry']:.3f} "
      f"(classical field of the same rms: {a_ref['classical_asymmetry']:.3f})")
enh = {k: asymmetry_under_bsv(lambda e, k=k: e**k, 1.0, reference_amplitude=1.0)["enhancement"] for k in (3, 9, 15)}
print("enhancement over the classical second colour for a law E^k:", {k: round(v, 2) for k, v in enh.items()})

at = {n: autler_townes_bsv(3.0, order=n) for n in (0, 1, 2, 5)}
for n, r in at.items():
    print(f"ATI order {n}: mean splitting {r['mean_splitting']:.3f}, rms {r['rms_splitting']:.3f} "
          f"(coherent driving: {r['coherent_splitting']:.1f} at every order)")

er = ati_photon_erasure(0.5)
alphas = {k: ati_photon_erasure(0.8, subtracted=k)["cat_alpha"] for k in (1, 3, 5)}
print(f"one erased photon from squeezed vacuum (r = 0.5): fidelity to an {er['parity']} cat {er['cat_fidelity']:.4f}; "
      f"cat amplitude for 1, 3, 5 erased photons at r = 0.8: {[round(v, 3) for v in alphas.values()]}")

# %% [markdown]
# ## 5. A boost is a measurement of the driver, within limits
#
# For a gamma intensity law of shape $M$ ($M = 1$ thermal; in `bsv_ionization` the shape itself is called `modes`) a
# rate $\propto I^n$ is boosted by $\Gamma(M+n)/\Gamma(M)M^n$, so a measured effective-intensity ratio at a known order
# fixes $M$ (`quantum_boost`, `infer_mode_number`); $M < 1$ means statistics beyond thermal light. The measured photon
# distribution of BSV has a power-law tail with exponent 1.31 (`bsv_source.heavy_tail`): every moment of order one or
# more diverges for it, so a boost computed from that fit is set by where the fit is truncated, not by the data.
# `heavy_tail_boost_validity` says so instead of returning a number.

# %%
from ultrafastq.strong_field import heavy_tail_boost_validity, infer_mode_number, quantum_boost

ratio = quantum_boost(6, 0.4)["effective_intensity_ratio"]
back = infer_mode_number(ratio, 6.0)
print(f"shape 0.4, order 6: effective-intensity ratio {ratio:.3f} -> inferred shape {back['modes']:.6f}, "
      f"super-thermal: {back['super_thermal']}")
hv = heavy_tail_boost_validity(1.31, 5)
print(f"tail exponent 1.31, order 5: moment exists {hv['moment_exists']}; {hv['reason']}")

# %% [markdown]
# ## Checks
#
# The entropy from photon absorption falls as the driver grows, the current coupling's does not depend on it; the
# two-direction closed form equals the Gram-matrix route and reaches ln 2 or the binary entropy; the physical coupling
# gives $10^{-10}$ nats in a free-space focus and ln 2 only in nanometre modes; the coupled state is entangled for every
# coupling and separable without it; momentum alone witnesses nothing; the EPR product matches its closed form; BSV needs
# fewer shots; the BSV asymmetry vanishes alone and grows with the nonlinearity; the Autler-Townes closed forms hold;
# one erased photon heralds an odd cat; the mode number round-trips; the heavy tail is flagged.

# %%
s = list(S_energy.values())
assert s[0] > s[1] > s[2] and s[2] < 1e-4 < s[0]
assert all(np.diff(S_current) > 0) and abs(S_current_big / S_current[kappas == 0.3][0] - 1) < 0.05
assert all(abs(S_qubit[wf] - S_gram[wf]) < 1e-10 for wf in S_qubit) and abs(S_qubit[0.5] - np.log(2)) < 1e-10
assert abs(S_qubit[0.8] - (-(0.8 * np.log(0.8) + 0.2 * np.log(0.2)))) < 1e-6
assert abs(absorbed_photons(np.array([0.0]))[0] - 1 / 0.057) < 1e-9
assert phys[10e-6]["entropy_one_electron"] < 1e-9 and 0.01 < phys[10e-9]["entropy_one_electron"] < 0.1
assert phys[1.7e-9]["entropy_one_electron"] > 0.95 * np.log(2)
assert abs(nus[0.0] - 0.5) < 1e-12 and all(v < 0.5 for k, v in nus.items() if k > 0)
assert st["max_difference_momentum"] < 1e-14 and st["max_difference_superposition"] > 1e-3
assert all(abs(r["product"] / r["closed_form"] - 1) < 1e-12 and r["entangled"] for r in epr.values())
assert event_budget(epr["one electron, kappa 1e-4"]["product"], 3.0) > 1e15 > 1e5 > event_budget(epr["1e6 electrons, kappa 1e-4"]["product"], 3.0)
assert budget["bsv_shots"] < budget["coherent_shots"]
assert abs(a_alone["asymmetry"]) < 1e-12 and abs(a_ref["asymmetry"]) > 0.1
assert abs(enh[3] - 1) < 1e-9 and enh[9] > 10 and enh[15] > enh[9]
assert abs(at[0]["rms_splitting"] - 3.0) < 1e-9 and abs(at[0]["mean_splitting"] / 3.0 - np.sqrt(2 / np.pi)) < 1e-9
assert all(at[a]["mean_splitting"] < at[b]["mean_splitting"] for a, b in ((0, 1), (1, 2), (2, 5)))
assert abs(at[5]["rms_splitting"] - 3.0 * np.sqrt(11)) < 1e-9
assert er["cat_fidelity"] > 0.98 and er["parity"] == "odd" and abs(er["norm_squared"] - np.sinh(0.5) ** 2) < 1e-9
assert alphas[1] < alphas[3] < alphas[5]
assert abs(back["modes"] - 0.4) < 1e-6 and back["super_thermal"]
assert hv["boost_is_cutoff_set"] and not hv["moment_exists"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - After ionization the electron and the driver are entangled through the photons taken and the current radiated;
#   the library computes the entropy exactly for coherent-state mixtures and evaluates the physical coupling of a mode.
# - Witnessing it needs more than the electron's momentum; `entanglement_witness` gives the EPR test and its event
#   budget.
# - BSV leaves phase-side signatures (asymmetry, Autler-Townes, photon erasure) whose models come from preprints, and
#   a measured boost reads the driver's statistics unless its tail makes the moment diverge.
# - Next: the showcase of this chapter, the electron clamp (6.12). The quantum state of the light emitted in HHG:
#   [Chapter 2](../02_quantum_hhg/README.md).
