# %% [markdown]
# An electron spectrometer measures the diagonal $\rho_{nn}$ of the electron's density matrix on its energy ladder. The
# coherences $\rho_{mn}$, which hold the attosecond structure of notebook 8.3, need a measurement that mixes energies
# before the spectrometer. This notebook runs three such schemes on the library's models and asks how well each one can
# be inverted.
#
# - **Electron homodyne.** A second PINEM interaction of known strength and scanned phase mixes neighbouring sidebands;
#   the spectra at enough phases determine $\rho$, which is then found by maximum likelihood (the route Jeng and Ropers
#   took on archival data, arXiv:2508.17594, a preprint).
# - **Continuous-variable shearing.** Two laser waves shifted in frequency by $\Delta$ split the electron into two paths
#   whose energies differ by $\delta = \hbar\Delta$ (Fang et al., arXiv:2606.25397, a preprint). The spectrum at relative
#   phase $\varphi$ is $I(E) = |a|^2\rho(E,E) + |b|^2\rho(E-\delta,E-\delta) + 2|ab|\,\mathrm{Re}[e^{i\varphi}\rho(E,E-\delta)]$,
#   and four phases give the coherence at shear $\delta$ in closed form,
#   $\rho(E, E-\delta) = [(I_0 - I_\pi) + i(I_{3\pi/2} - I_{\pi/2})]/4|ab|$. The library supplies that inversion map.
# - **PINEM spectrograms.** Spectra after interactions of several couplings are the diagonals of $\rho$ in several bases.
#   Oberender showed that the positivity constraint makes this reconstruction well posed while no global stability
#   estimate exists (arXiv:2603.15058, a preprint). The library measures the singular spectrum behind the second
#   statement and solves the constrained problem behind the first.
#
# **You will learn**
# - that a spectrum cannot tell a coherent wave packet from an incoherent mixture, and what can;
# - electron homodyne tomography with `measured_spectra` and `reconstruct_density_matrix`, its POVM in `povm`, and how
#   many of the numbers in $\rho$ a set of probe phases determines;
# - the closed-form shearing inversion (`measure`, `invert_shearing`, `reconstruct`) and its behaviour under counting noise;
# - condition numbers of the two forward maps (`stability_report`, `pinem_stability`) and what they do to the
#   least-squares inversion (`pinem_reconstruct(..., constrain=False)`);
# - the reconstruction over density matrices (`pinem_reconstruct`, accelerated projected gradient), which recovers
#   states that least squares cannot.
#
# Library modules used: `ultrafastq.dynamics` (`electron_tomography`, `cv_electron_tomography`), `ultrafastq.povm`,
# `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.dynamics import (coherence_profile, density_matrix, invert_shearing, measure, measured_spectra, noise_study,
                                 pinem_amplitudes, pinem_reconstruct, pinem_spectrograms, pinem_stability, psd_projection,
                                 reconstruct, reconstruct_density_matrix, sheared_spectrum, stability_report, state_fidelity)
from ultrafastq.povm import from_electron_homodyne
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
for arxiv in ("2508.17594", "2606.25397", "2603.15058"):
    e = provenance.PREPRINTS[arxiv]
    print(f"arXiv:{arxiv} ({e['status']}): {e['authors']}, '{e['title']}'")

# %% [markdown]
# The first scheme as a setup: an electron on its zero-loss level crosses a near field of $|g| = 1.2$ (a ladder of
# ±6 sidebands, §1's comb), and the electron homodyne of `povm.from_electron_homodyne` measures it: a reference
# interaction of strength 1 at the probe phase (0 here; §1 scans six phases) and then the energy readout, 13
# outcomes. The electron and the near field are drawn in colour with the function that models them,
# `pinem_amplitudes`.

# %%
viz.setup(viz.modelled("electrons", by="ultrafastq.dynamics.pinem_amplitudes", glyph="electron_gun",
                       gives=("electron",), start="zero-loss level"),
          viz.modelled("near field", by="ultrafastq.dynamics.pinem_amplitudes", glyph="near_field_structure",
                       takes=("electron",), gives=("electron",), g=1.2, n_max=6),
          from_electron_homodyne(6, 1.0))

# %% [markdown]
# ## 1. The spectrum is not enough
#
# Take the PINEM comb of $|g| = 1.2$ on a ladder of 13 levels, a pure state, and the same comb with every coherence
# removed, an incoherent mixture of energies. Their spectra coincide; a homodyne interaction of strength 1 and phase
# $\varphi$ separates them, because only coherences make the outcome depend on $\varphi$.

# %%
NM = 6
rho_pure = density_matrix(pinem_amplitudes(1.2, NM))
rho_mixed = np.diag(np.real(np.diag(rho_pure))).astype(complex)
phases = np.linspace(0.0, np.pi, 6)
hom_pure = measured_spectra(rho_pure, 1.0, phases, n_max=NM)
hom_mixed = measured_spectra(rho_mixed, 1.0, phases, n_max=NM)
print(f"same spectrum: {np.allclose(np.diag(rho_pure), np.diag(rho_mixed))}, purities {np.trace(rho_pure @ rho_pure).real:.3f} "
      f"and {np.trace(rho_mixed @ rho_mixed).real:.3f}")
for name, h in (("pure", hom_pure), ("mixed", hom_mixed)):
    s = h["spectra"]
    print(f"{name:5s}: largest change of the homodyne spectrum across the probe phases {np.max(s.max(0) - s.min(0)):.4f}")

# the same spectra from the library's POVM adapter (row by row, for the pure state's amplitudes)
amps = pinem_amplitudes(1.2, NM)
povm_rows = np.array([from_electron_homodyne(NM, 1.0 * np.exp(1j * p)).probability(amps) for p in phases])
rows = hom_pure["spectra"] / hom_pure["spectra"].sum(axis=1, keepdims=True)
print(f"measured_spectra vs povm.from_electron_homodyne: largest difference {np.max(np.abs(rows - povm_rows)):.1e}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
n = np.arange(-NM, NM + 1)
for ax, (name, h) in zip(axes, (("coherent comb", hom_pure), ("incoherent mixture", hom_mixed))):
    mesh = ax.pcolormesh(n, phases / np.pi, h["spectra"] * len(phases), shading="nearest", cmap="viridis", vmin=0, vmax=0.45)
    ax.set(xlabel="final sideband index", title=f"homodyne spectra: {name}")
axes[0].set_ylabel(r"probe phase $\varphi/\pi$")
cbar = fig.colorbar(mesh, ax=axes, label="probability")

# %% [markdown]
# ## 2. Maximum-likelihood homodyne tomography
#
# `measured_spectra` also returns the POVM elements of every (phase, outcome) pair, and `reconstruct_density_matrix`
# finds the density matrix of maximum likelihood for them. It reports how far its result is from the data (`misfit`)
# and from the maximum (`likelihood_gap`), whether it converged, and how many of the $13^2 = 169$ real numbers of $\rho$
# the measurement records (`povm_rank`); when that is fewer than all of them, it warns that the data leave the state
# undetermined. One probe phase records 13 numbers. The reconstruction reproduces that spectrum, but so do many other
# states, and the one it returns misses both the populations and the coherences. Six phases record 78 of the 169
# numbers. That is not a complete tomography, but for the pure comb positivity is enough: it singles the comb out, and
# the reconstruction returns it. The same six phases do not pin down a mixed state (the comb with 30 % white noise
# below). About 25 phases record all 169 numbers. Counting noise enters by drawing a finite number of electrons per
# phase.

# %%
def homodyne_ml(data, povms):
    """Maximum likelihood, with the warnings it raises kept as (category, message) pairs to print."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = reconstruct_density_matrix(data, povms)
    return rec, [(w.category.__name__, str(w.message)) for w in caught]


single = measured_spectra(rho_pure, 1.0, [0.0], n_max=NM)
full = measured_spectra(rho_pure, 1.0, np.linspace(0.0, np.pi, 25), n_max=NM)
rho_part = 0.7 * rho_pure + 0.3 * np.eye(2 * NM + 1) / (2 * NM + 1)     # the comb mixed with white noise
hom_part = measured_spectra(rho_part, 1.0, phases, n_max=NM)
runs = {"one phase": (single, rho_pure), "six phases": (hom_pure, rho_pure), "25 phases": (full, rho_pure),
        "six phases, mixed state": (hom_part, rho_part)}
recs, warned = {}, {}
for label, (data, truth) in runs.items():
    rec, caught = homodyne_ml(data["probabilities"], data["povms"])
    recs[label], warned[label] = rec, caught
    pop = np.max(np.abs(np.diag(rec["rho"]) - np.diag(truth)))
    print(f"{label:24s}: {rec['povm_rank']:3d} of 169 numbers recorded; misfit {rec['misfit']:.0e} after "
          f"{rec['iterations']} iterations (converged {rec['converged']}); fidelity {state_fidelity(truth, rec['rho']):.7f}, "
          f"largest population error {pop:.1e}")
    for category, message in caught:
        print(f"    {category}: {message}")
rec_one, rec_six = recs["one phase"], recs["six phases"]
f_one, f_six = state_fidelity(rho_pure, rec_one["rho"]), state_fidelity(rho_pure, rec_six["rho"])
f_part = state_fidelity(rho_part, recs["six phases, mixed state"]["rho"])
pop_err = {name: np.max(np.abs(np.diag(r["rho"]) - np.diag(rho_pure))) for name, r in (("one", rec_one), ("six", rec_six))}

rng = np.random.default_rng(42)
fid_noise, noise_recs = {}, {}
for electrons in (10**3, 10**4, 10**5):
    counts = np.concatenate([rng.multinomial(electrons, row / row.sum()) for row in hom_pure["spectra"]]).astype(float)
    rec, caught = homodyne_ml(counts / counts.sum(), hom_pure["povms"])     # the same 78-of-169 warning each time
    fid_noise[electrons], noise_recs[electrons] = state_fidelity(rho_pure, rec["rho"]), (rec, caught)
    print(f"{electrons:>7d} electrons per phase: fidelity {fid_noise[electrons]:.4f}, likelihood gap {rec['likelihood_gap']:.0e} "
          f"(converged {rec['converged']}), misfit {rec['misfit']:.1e} (the counting noise)")

fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
for ax, (title, r) in zip(axes, (("true state", rho_pure), (f"one phase, F = {f_one:.2f}", rec_one["rho"]),
                                 (f"six phases, F = {f_six:.6f}", rec_six["rho"]))):
    ax.imshow(np.abs(r), cmap="magma", vmin=0, vmax=np.abs(rho_pure).max(), extent=(-NM - 0.5, NM + 0.5, NM + 0.5, -NM - 0.5))
    ax.set(xlabel="n", ylabel="m", title=f"$|\\rho_{{mn}}|$: {title}")
    ax.grid(False)
fig.tight_layout()

# %% [markdown]
# ## 3. The continuous-variable shearing scheme
#
# `measure(rho)` records the four-phase spectra for every shear (optionally with `shots` electrons per spectrum),
# `invert_shearing` applies the closed-form map and `reconstruct` adds the projection onto physical states
# (`psd_projection`). The test state is a chirped Gaussian wave packet on six energy levels, with its incoherent
# twin again sharing the spectrum. `coherence_profile` averages $|\rho_{i,i-s}|$ at each shear $s$.

# %%
d = 6
psi = np.exp(-0.5 * ((np.arange(d) - 2.5) / 1.5) ** 2) * np.exp(1j * 0.4 * np.arange(d))
psi = psi / np.linalg.norm(psi)
wave = np.outer(psi, psi.conj())
twin = np.diag(np.real(np.diag(wave))).astype(complex)
for name, r in (("wave packet", wave), ("mixture", twin)):
    raw = invert_shearing(measure(r))
    print(f"{name:11s}: exact data, largest inversion error {np.max(np.abs(raw - r)):.1e}; "
          f"coherence at shear 1, 2: {coherence_profile(raw)[1]:.4f}, {coherence_profile(raw)[2]:.4f}")
print(f"identical spectra at zero shear: {np.allclose(sheared_spectrum(wave, 0, 0.0), sheared_spectrum(twin, 0, 0.0))}")

print("\ncounting noise (electrons per recorded spectrum):")
cv_rows = []
for shots in (2_000, 20_000, 200_000):
    m = measure(wave, shots=shots, seed=3)
    rec = reconstruct(m, constrain=True)
    fid = state_fidelity(wave, rec["rho"])
    cv_rows.append((shots, fid, rec["min_eigenvalue_raw"]))
    print(f"  {shots:>7d}: fidelity {fid:.4f}; smallest eigenvalue before projection {rec['min_eigenvalue_raw']:+.4f}, "
          f"after {np.linalg.eigvalsh(rec['rho']).min():+.1e}")

study = noise_study(wave, shots=(1000, 10000, 100000), n_trials=8, seed=0)
for sh, c_err, u_err in zip(study["shots"], study["constrained"], study["unconstrained"]):
    print(f"  noise study, {sh:>6d} shots: error with positivity {c_err:.4f}, without {u_err:.4f}")

# %% [markdown]
# The inversion is exact on exact data and degrades smoothly with counting noise, which falls as $1/\sqrt{N}$. Noise
# pushes the raw estimate slightly outside the physical states (a negative eigenvalue). The projection repairs that and
# lowers the error by a quarter to a third: it returns the nearest density matrix, which is never farther from the true
# state than the raw estimate. The raw estimate is already close because this forward map is well conditioned, as the next
# section shows.
#
# ## 4. How stable is each inverse problem?
#
# Both forward maps are linear in the real parameters of a Hermitian $\rho$ ($d^2$ of them for $d$ levels).
# `stability_report(d)` gives the singular values of the shearing map, `pinem_stability(d, couplings)` those of the
# PINEM-spectrogram map, with its rank (informationally complete when it reaches $d^2$, `null_dimension` parameters
# left open otherwise) and the ratio of its largest to its smallest non-zero singular value, which is the condition
# number of a complete map. Each spectrogram is read here on the $d$ energies of the state, the default
# (`pad="whole"` reads every energy the interaction populates). We take the four couplings of the reference's setting
# and a richer set of 24 (eight phases at three strengths).

# %%
four = [0.2, 0.4j, 0.6, 0.8j]
rich = [a * np.exp(1j * p) for a in (0.3, 0.6, 0.9) for p in np.linspace(0, np.pi, 8, endpoint=False)]
dims = (5, 7, 9)
cv_rep = {dd: stability_report(dd) for dd in dims}
four_rep = {dd: pinem_stability(dd, four) for dd in dims}
rich_rep = {dd: pinem_stability(dd, rich) for dd in dims}
print(f"{'d':>3s} {'shearing: cond':>16s} {'4 couplings: rank':>19s} {'cond':>9s} {'24 couplings: rank':>20s} {'cond':>9s}")
for dd in dims:
    print(f"{dd:3d} {cv_rep[dd]['condition_number']:16.2f} {four_rep[dd]['rank']:>12d}/{dd * dd:<3d} {four_rep[dd]['condition_number']:12.2e}"
          f" {rich_rep[dd]['rank']:>13d}/{dd * dd:<3d} {rich_rep[dd]['condition_number']:12.2e}")
s9 = rich_rep[9]["singular_values"]
print(f"d = 9, 24 couplings: singular values 80 and 81 over the largest: {s9[79] / s9[0]:.1e} and {s9[80] / s9[0]:.1e}")
shifted = [a * np.exp(1j * p) for a in (0.3, 0.6, 0.9) for p in np.arange(8) * np.pi / 9]
shifted_rep = pinem_stability(9, shifted)
print(f"the same strengths at the phases k pi/9, d = 9: rank {shifted_rep['rank']}/81")

fig, ax = plt.subplots()
for dd, ls in zip(dims, ("-", "--", ":")):
    s = rich_rep[dd]["singular_values"]
    ax.semilogy(np.arange(1, s.size + 1) / s.size, s / s[0], "C0" + ls, label=f"PINEM, 24 couplings, d = {dd}")
    s = cv_rep[dd]["singular_values"]
    ax.semilogy(np.arange(1, s.size + 1) / s.size, s / s[0], "C1" + ls, label=f"shearing, d = {dd}")
ax.set(xlabel="singular value index / number of values", ylabel="singular value / largest", ylim=(1e-14, 2),
       title="singular spectra of the two forward maps")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()

# %% [markdown]
# The shearing map stays well conditioned (condition number near 3), because each coherence is measured directly. The
# PINEM map with four couplings has rank $4d$, short of $d^2$: those data cannot fix the state at all, and the ratio
# printed for it describes only the parameters it does fix. With 24 couplings the map is complete at $d = 5$ and 7, but
# its smallest singular values fall by orders of magnitude as $d$ grows. That is the missing global stability estimate
# of the reference, made concrete.
#
# At $d = 9$ the 24 couplings fix 80 of the 81 parameters, and the one they miss is missed exactly, not by round-off:
# a coherence $\rho_{n,n+\Delta}$ enters a spectrogram only through $e^{\pm i\Delta\varphi}$, and the eight phases
# $k\pi/8$ cannot tell $e^{-8i\varphi}$ from $e^{+8i\varphi}$, so the imaginary part of the coherence between the two
# end levels, $\rho_{0,8}$, is not measured. Its singular value is zero to round-off, eleven orders below the next one;
# the same strengths at the phases $k\pi/9$ fix all 81 parameters.
#
# ## 5. What the condition number does to data
#
# `pinem_reconstruct(..., constrain=False)` returns the least-squares solution of the linear problem. On spectrograms
# with Gaussian noise of standard deviation $\sigma$ per probability its error grows in proportion to $\sigma$, with a
# prefactor set by the small singular values, so it grows with the ladder size $d$; at $d = 9$, where the smallest
# non-zero singular value is $4\times10^{-6}$ of the largest, even $\sigma = 10^{-5}$ ruins the estimate. With the four
# couplings the solution is wrong even on exact data, because the null space of the map is invisible to the measurement
# and least squares returns the solution of least norm. Oberender proves that
# the positivity constraint makes the problem well posed; this section looks at the unconstrained side of that
# statement, the next one at the constraint.

# %%
def chirped_state(dd):
    amp = np.exp(-0.5 * ((np.arange(dd) - dd // 2) / 1.2) ** 2) * np.exp(1j * 0.5 * np.arange(dd))
    return density_matrix(amp)


rng = np.random.default_rng(0)
noise_levels = (1e-5, 1e-4, 1e-3)
ls_error = {}
for dd in dims:
    target = chirped_state(dd)
    clean = pinem_spectrograms(target, rich)
    ls_error[dd] = [np.mean([np.linalg.norm(pinem_reconstruct(clean + rng.normal(0.0, sig, clean.shape), dd, rich,
                                                              constrain=False) - target) for _ in range(3)])
                    for sig in noise_levels]
    print(f"d = {dd}: least-squares error at sigma = 1e-5, 1e-4, 1e-3: " + ", ".join(f"{e:.2e}" for e in ls_error[dd]))

target7 = chirped_state(7)
exact_four = pinem_reconstruct(pinem_spectrograms(target7, four), 7, four, constrain=False)
noisy_rich = pinem_reconstruct(pinem_spectrograms(target7, rich) + rng.normal(0.0, 1e-3, (len(rich), 7)), 7, rich,
                               constrain=False)
print(f"\nfour couplings, exact data, d = 7: error {np.linalg.norm(exact_four - target7):.3f} (the null space is not measured)")
print(f"24 couplings, sigma = 1e-3, d = 7: smallest eigenvalue of the solution "
      f"{np.linalg.eigvalsh(0.5 * (noisy_rich + noisy_rich.conj().T)).min():+.3f} (not a density matrix)")

fig, ax = plt.subplots()
for dd in dims:
    ax.loglog(noise_levels, ls_error[dd], "o-", label=f"d = {dd}")
ax.loglog(noise_levels, noise_levels, "k:", lw=1, label=r"error = $\sigma$")
ax.set(xlabel=r"noise $\sigma$ per probability", ylabel=r"error $\|\hat\rho - \rho\|_F$",
       title="least-squares PINEM tomography, 24 couplings")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 6. The positivity constraint
#
# `pinem_reconstruct` with its default `constrain=True` solves the least-squares problem over density matrices instead
# (positive semi-definite, unit trace). It runs an accelerated projected gradient (FISTA with restarts) with the step
# $1/L$, where $L = \|A\|^2$ is the Lipschitz constant of the gradient, and projects every step onto the density matrices
# with `psd_projection`. It stops when a step moves the estimate by less than $10^{-12}$; `full_output=True` returns the
# number of iterations and whether it converged, and a warning says when it did not. The problem is convex, so the
# iteration reaches the constrained optimum. We repeat the noise scan of section 5 and return to the four couplings.

# %%
c_error, iterations, converged = {}, {}, []
for dd in dims:
    target = chirped_state(dd)
    clean = pinem_spectrograms(target, rich)
    errs, its = [], []
    for sig in noise_levels:
        e_sig = []
        for _ in range(3):
            rec, info = pinem_reconstruct(clean + rng.normal(0.0, sig, clean.shape), dd, rich, full_output=True)
            e_sig.append(np.linalg.norm(rec - target))
            its.append(info["iterations"])
            converged.append(info["converged"])
        errs.append(np.mean(e_sig))
    c_error[dd], iterations[dd] = errs, its
    print(f"d = {dd}: constrained error at sigma = 1e-5, 1e-4, 1e-3: " + ", ".join(f"{e:.2e}" for e in errs)
          + f" ({min(its)}-{max(its)} iterations)")

four_c, four_info = pinem_reconstruct(pinem_spectrograms(target7, four), 7, four, full_output=True)
print(f"\nfour couplings, exact data, d = 7: constrained error {np.linalg.norm(four_c - target7):.1e}, fidelity "
      f"{state_fidelity(target7, four_c):.6f} after {four_info['iterations']} iterations (least squares: "
      f"{np.linalg.norm(exact_four - target7):.3f})")

# a mixed state: the four couplings (phases 0 and pi/2) do not see the imaginary part of a coherence of even order
mixed7 = 0.7 * target7 + 0.3 * np.eye(7) / 7
unseen = np.zeros((7, 7), complex)
unseen[2, 4], unseen[4, 2] = 1j, -1j
twin7 = mixed7 + 0.02 * unseen
twin_data = np.max(np.abs(pinem_spectrograms(twin7, four) - pinem_spectrograms(mixed7, four)))
print(f"mixed state and its twin: distance {np.linalg.norm(twin7 - mixed7):.3f}, smallest eigenvalue of the twin "
      f"{np.linalg.eigvalsh(twin7).min():.3f}, largest difference of their four spectrograms {twin_data:.1e}")

fig, ax = plt.subplots()
for dd, col in zip(dims, ("C0", "C1", "C2")):
    ax.loglog(noise_levels, ls_error[dd], "o--", color=col, label=f"least squares, d = {dd}")
    ax.loglog(noise_levels, c_error[dd], "s-", color=col, label=f"density matrices, d = {dd}")
ax.set(xlabel=r"noise $\sigma$ per probability", ylabel=r"error $\|\hat\rho - \rho\|_F$",
       title="PINEM tomography with and without the constraint")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()

# %% [markdown]
# The constrained error stays proportional to $\sigma$ at every ladder size, between three and thirteen times the noise,
# while least squares breaks down at $d = 9$. The four couplings leave 21 of the 49 parameters of a seven-level
# Hermitian matrix unmeasured, yet the constrained solution is the pure test state to $10^{-9}$: among the matrices
# that reproduce the data, positivity singles out the pure state. That is the reference's point about the constraint,
# seen on one example. It does not carry over to a mixed state: the test state mixed with 30 % of the maximally mixed
# state and its twin, which differs in the imaginary part of one coherence of order two, are both density matrices and
# have the same four spectrograms.

# %% [markdown]
# ## Checks
#
# The homodyne spectra separate the coherent comb from its mixture and agree with the POVM adapter; every reconstruction
# converges and reproduces its data; one phase (13 of 169 numbers) leaves the state undetermined and says so, six phases
# (78) single out the pure comb but not the mixed state, and 25 phases record all 169 without a warning; noise lowers
# the fidelity gracefully; the shearing inversion is exact and
# separates wave packet from mixture, its projection returns a physical state, and its fidelity rises with counts; the
# shearing map is well conditioned while the PINEM maps are rank-deficient (four couplings) or ill-conditioned with a
# condition number that grows with $d$ (24 couplings); the least-squares error is linear in the noise where the map is
# resolved ($d = 5, 7$), grows with $d$, and does not vanish on exact data when the map is rank-deficient; the
# constrained reconstruction converges, is linear in the noise at every $d$ and below least squares, and recovers the
# pure state from the four couplings; the 24 couplings miss exactly one parameter at $d = 9$, which other phases fix;
# a mixed state shares its four spectrograms with another density matrix.

# %%
assert np.max(hom_mixed["spectra"].max(0) - hom_mixed["spectra"].min(0)) < 1e-12
assert np.max(hom_pure["spectra"].max(0) - hom_pure["spectra"].min(0)) > 0.05
assert np.max(np.abs(rows - povm_rows)) < 1e-12
assert all(r["converged"] and r["misfit"] < 2e-8 for r in recs.values())
assert [r["povm_rank"] for r in recs.values()] == [13, 78, 169, 78] and recs["25 phases"]["informationally_complete"]
assert all([c for c, _ in warned[k]] == ["UserWarning"] for k in ("one phase", "six phases", "six phases, mixed state"))
assert not warned["25 phases"] and "13 of the 169" in warned["one phase"][0][1]
assert f_six > 1 - 1e-6 and f_one < 0.5 and pop_err["one"] > 0.1 and pop_err["six"] < 1e-6 and f_part < 0.99
assert state_fidelity(rho_pure, recs["25 phases"]["rho"]) > 1 - 1e-6
assert fid_noise[10**5] > fid_noise[10**3] and fid_noise[10**5] > 0.99
assert all(r["converged"] and r["likelihood_gap"] <= 1e-8 and [c for c, _ in w] == ["UserWarning"] for r, w in noise_recs.values())
assert np.max(np.abs(invert_shearing(measure(wave)) - wave)) < 1e-12 and np.max(np.abs(invert_shearing(measure(twin)) - twin)) < 1e-12
assert coherence_profile(wave)[1] > 0.1 and coherence_profile(twin)[1] < 1e-12
assert cv_rows[-1][1] > cv_rows[0][1] and cv_rows[-1][1] > 0.99 and min(r[2] for r in cv_rows) < 0
assert abs(np.trace(psd_projection(invert_shearing(measure(wave, shots=2000, seed=3)))).real - 1) < 1e-12
assert all(cv_rep[dd]["condition_number"] < 5 for dd in dims)
assert all(four_rep[dd]["rank"] == 4 * dd and not four_rep[dd]["informationally_complete"] for dd in dims)
assert rich_rep[5]["informationally_complete"] and rich_rep[7]["informationally_complete"]
assert rich_rep[9]["rank"] == 80 and rich_rep[9]["null_dimension"] == 1 and s9[80] < 1e-9 * s9[79]
assert shifted_rep["informationally_complete"]
assert four_rep[7]["null_dimension"] == 21
assert twin_data < 1e-12 and np.linalg.eigvalsh(twin7).min() > 0.01 and np.linalg.norm(twin7 - mixed7) > 0.02
conds = [rich_rep[dd]["condition_number"] for dd in dims]
assert conds[0] < conds[1] < conds[2] and conds[2] > 1e3 * conds[0]
for dd in (5, 7):
    e = ls_error[dd]
    assert 5 < e[1] / e[0] < 20 and 5 < e[2] / e[1] < 20
assert ls_error[5][1] < ls_error[7][1] < ls_error[9][1] and ls_error[7][1] > 10 * ls_error[5][1] and ls_error[9][0] > 0.3
assert np.linalg.norm(exact_four - target7) > 0.1
assert np.linalg.eigvalsh(0.5 * (noisy_rich + noisy_rich.conj().T)).min() < -1e-3
assert all(converged) and four_info["converged"]
for dd in dims:
    e = c_error[dd]
    assert 5 < e[1] / e[0] < 20 and 5 < e[2] / e[1] < 20 and e[2] < 0.02
    assert all(c < u for c, u in zip(e, ls_error[dd])) and all(c < 15 * sig for c, sig in zip(e, noise_levels))
assert np.linalg.norm(four_c - target7) < 1e-6 and state_fidelity(target7, four_c) > 0.99
assert np.linalg.eigvalsh(four_c).min() > -1e-12 and abs(np.trace(four_c).real - 1) < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Spectra alone fix the populations; a phase-scanned homodyne interaction records the coherences. Six probe phases
#   record 78 of the 169 numbers of the 13-level state, enough with positivity for the pure comb (fidelity 0.9999999)
#   but not for a mixed state; about 25 phases are complete. `reconstruct_density_matrix` says when the data leave the
#   state open.
# - The continuous-variable shearing scheme has a closed-form, well-conditioned inversion: four phases per shear give
#   each coherence directly, and a projection keeps the estimate physical under counting noise.
# - Tomography from PINEM spectrograms is rank-deficient with few couplings and increasingly ill-conditioned as the
#   ladder grows even with many: least squares amplifies noise far more at $d = 9$ than at $d = 5$, and returns
#   matrices that are not states.
# - Reconstructing over density matrices removes both problems for the pure test state. The error stays below fifteen
#   times the noise at every ladder size, and the four couplings alone fix the state; they do not fix a mixed state.
# - Next: the photon side. With quantum light the electron spectrum records the light's photon statistics ([8.5](05_qpinem_photon_statistics.ipynb)).
# - Inference, confidence regions and evidence in general: [chapter 7](../07_detection_inference_evidence/README.md).
