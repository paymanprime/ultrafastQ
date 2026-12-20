# %% [markdown]
# Notebook 8.6 heralded Fock states with an electron that started on one energy level. Shape the electron first, into a
# coherent superposition of energy levels $\sum_k c_k|k\rangle$, and the same interaction does something new. On the
# electron's phase cylinder (notebook 8.3) the ladder shift $b$ is the phase factor $e^{i\theta}$, so the Q-PINEM operator
# acts as a displacement of the light that depends on the electron's phase,
#
# $$S\,|\theta\rangle_e|\psi\rangle = |\theta\rangle_e\, D(-g^* e^{i\theta})\,|\psi\rangle:$$
#
# a conditional displacement. An electron comb with teeth on every second level, $k = 0, \pm2, \pm4, \dots$, has its
# phase concentrated at $\theta = 0$ and $\theta = \pi$, so the light is displaced by $\mp g^*$ at once. Measuring the
# electron's final energy $k_f$ erases which way, and the light is left in $|{-g^*}\rangle + (-1)^{k_f}|g^*\rangle$: an even
# or odd cat state, selected by the parity of the detected energy. This is the scheme family of Dahan et al.
# (Phys. Rev. X 13, 031001 (2023)) that `dynamics.FreeElectronCatGenerator` implements.
#
# **You will learn**
# - why a two-tooth electron on vacuum heralds only a single photon (energy conservation);
# - how a many-tooth comb heralds even and odd cats, and how close they are to ideal cats;
# - that every energy channel well inside the comb heralds a cat, with the amplitude set by the coupling;
# - diagnostics of the heralded states through `qutip_bridge` (parity, $g^{(2)}$, Mandel $Q$, the truncation check).
#
# Library modules used: `ultrafastq.dynamics` (`FreeElectronCatGenerator`), `ultrafastq.qutip_bridge`,
# `ultrafastq.viz`. QuTiP is required.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import ultrafastq as uq
from ultrafastq.dynamics import FreeElectronCatGenerator
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.qutip_bridge import check_truncation, g2_qobj, mandel_q_qobj
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}, qutip {qt.__version__}")


def cat(beta, dim, parity):
    """Normalised cat state |beta> + parity |-beta> on a Fock space of dimension dim."""
    return (qt.coherent(dim, beta) + parity * qt.coherent(dim, -beta)).unit()


def best_cat(rho, dim, parity, amplitudes=np.linspace(0.3, 3.0, 271)):
    """Largest fidelity with a real-amplitude cat of the given parity, and the amplitude that achieves it."""
    fids = [qt.fidelity(rho, cat(b, dim, parity)) ** 2 for b in amplitudes]
    i = int(np.argmax(fids))
    return fids[i], amplitudes[i]

# %% [markdown]
# ## 1. A two-tooth electron on vacuum heralds a photon, not a cat
#
# `FreeElectronCatGenerator(g, n_electron, n_photon)` builds the interaction once; `heralded_state(light, teeth, k_f)`
# prepares the electron as an equal superposition of the given ladder teeth, applies the interaction and conditions on
# the final energy $k_f$. It returns the light's density matrix, the herald probability and a Wigner-negativity
# measure, $\int|W| - 1$ on a grid. Take teeth $\pm1$ and the empty mode: the only path that ends at $k_f = 0$ starts
# on tooth $+1$ and emits one photon, so the herald gives $|1\rangle$ whatever the coupling.

# %%
NE, NPH = 16, 30
vacuum = qt.basis(NPH, 0)
for g in (0.3, 1.5):
    gen = FreeElectronCatGenerator(g=g, n_electron=8, n_photon=NPH)
    out = gen.heralded_state(vacuum, electron_teeth=[-1, 1], herald_sideband=0)
    pops = np.real(np.diag(out["photon_state"].full()))
    print(f"|g| = {g}: herald probability {out['herald_probability']:.4f}, photon populations {np.round(pops[:4], 6)}, "
          f"Wigner negativity {out['wigner_negativity']:.3f}")

# %% [markdown]
# The experiment of §2 as a setup: an electron prepared as a comb of eleven teeth on the even levels from $-10$ to
# $10$ (`comb_electron`) crosses the near field of an empty mode, `FreeElectronCatGenerator` with $|g| = 1.5$ (it
# computes on a ladder of ±16 sidebands and 30 Fock states, which the setup does not print; the electrons print
# their comb's teeth, −10 to 10, even). Its final energy, read by an ideal spectrometer, heralds the light, which
# leaves open: the notebook computes its state.

# %%
G = 1.5
teeth = list(range(-10, 11, 2))
gen = FreeElectronCatGenerator(g=G, n_electron=NE, n_photon=NPH)
viz.setup(viz.modelled("comb electrons", by="ultrafastq.dynamics.FreeElectronCatGenerator.comb_electron",
                       glyph="electron_gun", gives=("electron",), teeth="−10 to 10, even"),
          gen, [viz.arm(ElectronSpectrometer()), viz.arm(name="heralded light")])

# %% [markdown]
# ## 2. A comb of eleven teeth heralds even and odd cats
#
# Teeth on the even levels from $-10$ to $10$ and a coupling $|g| = 1.5$. From vacuum an electron that ends at $k_f$
# came from a tooth $k \ge k_f$ and left $k - k_f$ photons; with even teeth that number has the parity of $k_f$. We
# herald on $k_f = 0$ and $k_f = -1$ and compare with ideal cats of amplitude $\beta = |g|$.

# %%
heralded = {}
for kf in (0, -1):
    out = gen.heralded_state(vacuum, electron_teeth=teeth, herald_sideband=kf)
    parity = 1 if kf % 2 == 0 else -1
    rho = out["photon_state"]
    f_exact = qt.fidelity(rho, cat(G, NPH, parity)) ** 2
    f_best, b_best = best_cat(rho, NPH, parity)
    heralded[kf] = (out, f_exact, f_best, b_best)
    print(f"k_f = {kf:2d}: herald probability {out['herald_probability']:.4f}, fidelity with the "
          f"{'even' if parity > 0 else 'odd'} cat of amplitude {G}: {f_exact:.6f} (best {f_best:.6f} at {b_best:.2f}), "
          f"Wigner negativity {out['wigner_negativity']:.3f}")

# %% [markdown]
# The two heralded states, as the `phase_space` view draws them from their QuTiP density matrices: the even cat of
# $k_f = 0$, with $W(0, 0) = +1/\pi$, and the odd cat of $k_f = -1$, with $W(0, 0) = -1/\pi$, each with its two
# lobes at $x = \pm\sqrt2 \cdot 1.5$ and the interference fringes between them, against the vacuum's circle
# (dashed).

# %%
display(*(viz.mechanism(heralded[kf][0]["photon_state"], "phase_space") for kf in (0, -1)))

# %% [markdown]
# The fidelities fall short of one only because the comb is finite: tooth $k$ can contribute at most $k - k_f$ photons, so
# the cat's photon distribution is cut above $10 - k_f$. With seven teeth instead of eleven the cut is at six photons.

# %%
out7 = gen.heralded_state(vacuum, electron_teeth=list(range(-6, 7, 2)), herald_sideband=0)
f7 = qt.fidelity(out7["photon_state"], cat(G, NPH, 1)) ** 2
print(f"seven teeth, k_f = 0: fidelity {f7:.4f}, herald probability {out7['herald_probability']:.4f}")

# %% [markdown]
# ## 3. Every channel inside the comb heralds a cat
#
# The electron ends somewhere on the ladder, and each final energy well inside the comb heralds a cat whose parity is
# that of $k_f$. The photon-number parity $\langle(-1)^{\hat n}\rangle$ makes this visible: $+1$ for an even cat, $-1$ for
# an odd one. Near the comb's edges the cats are cut (too few teeth above $k_f$ at the top, missing low photon numbers
# at the bottom), so we look at the nine channels from $-6$ to $2$.

# %%
parity_op = (1j * np.pi * qt.num(NPH)).expm()
channels = list(range(-6, 3))
probs, parities, fids = [], [], []
for kf in channels:
    out = gen.heralded_state(vacuum, electron_teeth=teeth, herald_sideband=kf)
    rho = out["photon_state"]
    par = float(np.real(qt.expect(parity_op, rho)))
    sign = 1 if kf % 2 == 0 else -1
    probs.append(out["herald_probability"])
    parities.append(par)
    fids.append(qt.fidelity(rho, cat(G, NPH, sign)) ** 2)
    print(f"k_f = {kf:2d}: probability {probs[-1]:.4f}, parity {par:+.6f}, fidelity with the ideal cat {fids[-1]:.4f}")
print(f"probability of landing in one of these {len(channels)} channels: {sum(probs):.3f}")

fig, ax = plt.subplots()
ax.bar(channels, probs, color=["C0" if kf % 2 == 0 else "C1" for kf in channels])
ax.set(xlabel="detected final energy $k_f$", ylabel="herald probability", title="even (blue) and odd (orange) cat heralds")
fig.tight_layout()

# %% [markdown]
# ## 4. The cat's amplitude is the coupling
#
# The two displacements are $\pm g^*$, so the heralded cat has amplitude $|g|$. A scan of the coupling with a comb wide
# enough for the largest cats (teeth up to $\pm14$) recovers the amplitude from the best-fitting ideal cat.

# %%
wide = list(range(-14, 15, 2))
amp_scan = []
for g in (0.8, 1.2, 1.6, 2.0):
    gen_g = FreeElectronCatGenerator(g=g, n_electron=NE, n_photon=NPH)
    out = gen_g.heralded_state(vacuum, electron_teeth=wide, herald_sideband=0)
    f_best, b_best = best_cat(out["photon_state"], NPH, 1)
    amp_scan.append((g, b_best, f_best, out["herald_probability"]))
    print(f"|g| = {g:.1f}: best even cat amplitude {b_best:.2f}, fidelity {f_best:.5f}, herald probability {out['herald_probability']:.4f}")

# %% [markdown]
# ## 5. Diagnostics through the QuTiP bridge
#
# `qutip_bridge` evaluates the photon statistics of any Qobj. An even cat of amplitude $\beta$ has
# $g^{(2)}(0) = \coth^2\beta^2 > 1$ and an odd one $\tanh^2\beta^2 < 1$, both close to one at $\beta = 1.5$.
# `check_truncation` reports the population of the top Fock level (it warns above $10^{-6}$, the library's truncation
# policy).

# %%
for kf in (0, -1):
    rho = heralded[kf][0]["photon_state"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # a truncation warning would stop the notebook here
        top = check_truncation(rho)
    print(f"k_f = {kf:2d}: g2 = {g2_qobj(rho):.4f}, Mandel Q = {mandel_q_qobj(rho):+.4f}, "
          f"mean photons {qt.expect(qt.num(NPH), rho):.4f}, top Fock population {top:.1e}")
for parity, name in ((1, "even"), (-1, "odd")):
    ideal = cat(G, NPH, parity)
    print(f"ideal {name} cat of amplitude {G}: g2 = {g2_qobj(ideal):.4f}, Mandel Q = {mandel_q_qobj(ideal):+.4f}")

# %% [markdown]
# ## 6. The electron's coherence is the resource
#
# On a coherent input $|\alpha\rangle$ a comb electron interferes photon-added and photon-subtracted paths and heralds
# a strongly non-Gaussian state even at a modest coupling, while an unshaped electron (a single tooth) at the same
# coupling heralds an almost Gaussian state.

# %%
gen_w = FreeElectronCatGenerator(g=0.3, n_electron=10, n_photon=NPH)
light = qt.coherent(NPH, 1.5)
comb_out = gen_w.heralded_state(light, electron_teeth=[-1, 1], herald_sideband=0)
single_out = gen_w.heralded_state(light, electron_teeth=[0], herald_sideband=0)
print(f"|g| = 0.3 on |alpha = 1.5>: two-tooth comb -> negativity {comb_out['wigner_negativity']:.3f} "
      f"(probability {comb_out['herald_probability']:.3f}); single tooth -> negativity {single_out['wigner_negativity']:.3f} "
      f"(probability {single_out['herald_probability']:.3f})")

# %% [markdown]
# ## Checks
#
# Energy conservation (a two-tooth electron on vacuum heralds $|1\rangle$); even and odd cats with fidelity above 0.999
# from the eleven-tooth comb, lower with seven teeth; parity $\pm1$ in every channel; cat amplitudes equal to the
# coupling; the truncation check below the policy threshold; the comb, not the coupling, makes the state non-Gaussian.

# %%
gen_check = FreeElectronCatGenerator(g=0.9, n_electron=8, n_photon=NPH)
assert np.real(gen_check.heralded_state(vacuum, electron_teeth=[-1, 1], herald_sideband=0)["photon_state"].full()[1, 1]) > 0.999
for kf in (0, -1):
    out, f_exact, f_best, b_best = heralded[kf]
    assert f_exact > 0.999 and abs(b_best - G) < 0.02 and out["wigner_negativity"] > 0.3
assert f7 < heralded[0][1] and f7 > 0.99
for kf, par, f in zip(channels, parities, fids):
    assert abs(par - (1 if kf % 2 == 0 else -1)) < 1e-9 and f > 0.99
assert 0.3 < sum(probs) < 1.0
for g, b_best, f_best, _ in amp_scan:
    assert abs(b_best - g) < 0.05 and f_best > 0.99
assert check_truncation(heralded[0][0]["photon_state"]) < 1e-6
assert abs(g2_qobj(cat(G, NPH, 1)) - 1 / np.tanh(G**2) ** 2) < 1e-6 and abs(g2_qobj(cat(G, NPH, -1)) - np.tanh(G**2) ** 2) < 1e-6
assert comb_out["wigner_negativity"] > 0.3 and single_out["wigner_negativity"] < 0.05
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A comb-shaped electron is a conditional displacement of the light; detecting its energy heralds a superposition of
#   the two displaced states, an even or odd cat according to the parity of the detected energy.
# - From vacuum the cat's amplitude is the coupling $|g|$ and its fidelity is limited only by the width of the comb;
#   every energy channel well inside the comb heralds a cat. A cat of amplitude 1.5 needs a single-electron coupling of 1.5, which is the
#   experimental challenge of the scheme.
# - Without the electron's coherence (one tooth, or two teeth on vacuum) the herald gives Fock or near-Gaussian states.
# - Cat states from strong-field processes, conditioned on the driver: [chapter 2](../02_quantum_hhg/README.md) and
#   [chapter 6](../06_strong_field_quantum_optics/README.md).
