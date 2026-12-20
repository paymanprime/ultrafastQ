# %% [markdown]
# TDCIS keeps the Hartree-Fock orbitals fixed and adds single excitations. The time-dependent complete-active-space
# self-consistent field (TD-CASSCF; Sato and Ishikawa, Phys. Rev. A 88, 023402 (2013); for two electrons the MCTDHF of
# Zanghellini et al. 2003 and Caillat et al. 2005) lets the orbitals themselves move and keeps every configuration of
# the active electrons in them. For an active pair in a spin singlet over a frozen core,
#
# $$\Psi(\mathbf r_1, \mathbf r_2) = \sum_{pq} C_{pq}\,\phi_p(\mathbf r_1)\,\phi_q(\mathbf r_2) \times \text{(singlet)},
# \qquad C = C^T,\ \ \sum|C_{pq}|^2 = 1,$$
#
# with $n$ orthonormal orbitals of fixed magnetic numbers on the FE-DVR grid of the Hartree-Fock and TDCIS engines.
# The orbitals follow the Dirac-Frenkel equations, $C$ the CI equations in the moving orbitals; a step is an
# exponential-time-differencing Runge-Kutta scheme of fourth order. "CAS(2, n)" is two electrons in $n$ orbitals.
#
# **You will learn**
# - the ladder CAS(2,1) = Hartree-Fock, CAS(2,2), CAS(2,5) of helium: energies toward the exact value, natural
#   occupations, and the static polarizability against the exact one and TDCIS;
# - the identities of cell tdcasscf-singles-tdcis: frozen-orbital singles are TDCIS, one orbital is time-dependent
# Hartree-Fock;
# - the norm balance with an absorber, the cost of a step, and the check that refuses a step too
# long for the scheme;
# - why a step keeps only the eigenmodes it resolves, and how a weakly occupied orbital bounds the step;
# - runs resumed from checkpoints.
#
# Library modules used: `ultrafastq.manybody` (`tdcasscf`, `tdcis`, `hartree_fock`), `ultrafastq.tdse3d.pulses`, `ultrafastq.viz`.

# %%
import os
import textwrap
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.manybody import (HELIUM_EXACT, TDCASSCF, TDCIS, PartialWaveSpace, cis_singles_matrix,
                                 frozen_singles_run, hartree_fock, tdhf_pair)
from ultrafastq.tdse3d import LibraryPulse
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# Helium's Hartree–Fock reference of §1's ladder (the grid to 40 bohr) as the `hf_orbitals` view draws it: the 1s
# orbital with its energy, Koopmans' $-\varepsilon_{1s}$ against the measured ionization potential. The rungs above
# it add correlation, whose natural occupations no view draws: they stay in the tables below.

# %%
viz.mechanism(hartree_fock("He", r_max=40.0), "hf_orbitals")

# %% [markdown]
# ## 1. The ladder of helium's ground state
#
# `PartialWaveSpace(reference, L)` holds the partial waves $l \le L$ on the reference's grid (here Hartree-Fock helium
# to 40 bohr, $L = 3$), with the two-electron integrals from the exact radial Poisson solves. `TDCASSCF(space, m)`
# takes the magnetic numbers of the active orbitals: `(0,)` is one orbital (Hartree-Fock), `(0, 0)` adds a second s
# orbital, `(0, 0, 0, 1, -1)` three s and a p triplet (1s, 2s, 2p in spirit). `ground_state()` relaxes orbitals and
# coefficients in imaginary time; a static field $F$ gives the polarizability from the energy,
# $\alpha = -2\,[E(F) - E(0)]/F^2$. Each rung lowers the energy (the method is variational) toward the exact
# $-2.903724$ hartree (Drake).

# %%
he40 = hartree_fock("He", r_max=40.0)
space = PartialWaveSpace(he40, 3)
F = 0.005
ladder = []
for m in [(0,), (0, 0), (0, 0, 0, 1, -1)]:
    t0 = time.perf_counter()
    engine = TDCASSCF(space, m)
    s0 = engine.ground_state(tol=1e-13, res_tol=1e-9)
    sF = engine.ground_state(guess=s0.orbitals, F=F, tol=1e-13, res_tol=1e-9)
    alpha = -2 * (sF.info["energy"] - s0.info["energy"]) / F**2
    ladder.append((len(m), s0.info["energy"], alpha, s0.info["occupations"], time.perf_counter() - t0))
alpha_tdcis = float(np.real(TDCIS(he40, [(1, 0)], l_max=3, coupling="full", parity=-1).polarizability([0.0]))[0])
ALPHA_EXACT = 1.383192174455          # helium, nonrelativistic, infinite nuclear mass (Lach, Jeziorski and Szalewicz 2004)
print(f"{'CAS':>8s} {'E (hartree)':>13s} {'E - E_exact':>12s} {'alpha (a0^3)':>13s}  natural occupations")
for n, E, alpha, occ, sec in ladder:
    print(f"CAS(2,{n}) {E:13.7f} {E - HELIUM_EXACT:12.2e} {alpha:13.4f}  {np.array2string(occ[:3], precision=4)}"
          f"  ({sec:.0f} s)")
print(f"Hartree-Fock (hartree_fock): E = {he40.total_energy:.7f}; TDCIS alpha = {alpha_tdcis:.4f}; "
      f"exact: E = {HELIUM_EXACT}, alpha = {ALPHA_EXACT}")

fig, ax = plt.subplots()
ax.plot([n for n, *_ in ladder], [E - HELIUM_EXACT for _, E, *_ in ladder], "o-")
ax.set(xlabel="active orbitals n of CAS(2, n)", ylabel=r"$E - E_{\rm exact}$ (hartree)", yscale="log",
       title="Helium's correlation energy, recovered rung by rung")
fig.tight_layout()

# %% [markdown]
# Hartree-Fock underestimates the polarizability by 4 %, CAS(2,2) overshoots it by 5 %, CAS(2,5) comes within 0.02 %
# of the exact value, and TDCIS (the frozen Hartree-Fock orbitals and their singles) lies 1 % above it. A ladder is
# only trustworthy once successive rungs agree.
#
# ## 2. Cell tdcasscf-singles-tdcis: the identities with TDCIS and TDHF
#
# Two limits tie TD-CASSCF to the engines before it. With the orbitals frozen at the Hartree-Fock pair, the singles
# block of the generic two-electron Hamiltonian (`cis_singles_matrix`, built without any Fock operator) must equal
# TDCIS's matrix in the same virtual basis, and their dynamics must agree; with one orbital the pair is
# time-dependent Hartree-Fock (`tdhf_pair`, a separate implementation), and the two propagations differ only by
# their fourth-order step errors. ("One determinant equals TDCIS" does not hold: one determinant evolving freely is
# TDHF; TDCIS is the frozen determinant with its singles.)

# %%
he20 = hartree_fock("He", r_max=20.0)
L = 2
cis = TDCIS(he20, [(1, 0)], l_max=L, e_cut=3.0, coupling="full")
sp20 = PartialWaveSpace(he20, L)
phi_hf = np.zeros((L + 1, sp20.N))
phi_hf[0] = cis.occ_vec[(1, 0)]
virtuals = []
for l in range(L + 1):
    for j in range(cis.U[l].shape[1]):
        f = np.zeros((L + 1, sp20.N))
        f[l] = cis.U[l][:, j]
        virtuals.append(f)
blocks = cis_singles_matrix(sp20, phi_hf, np.array(virtuals))
H_cis = cis.hamiltonian_matrix()
fock_norm = max(float(np.max(np.abs(np.linalg.eigvalsh(he20.fock_matrix(l))))) for l in range(L + 1))
off = blocks["A"] - H_cis
np.fill_diagonal(off, 0.0)
offdiag = float(np.max(np.abs(off)) / fock_norm)
weak = LibraryPulse(0.02, 0.3, 1.0)
t_weak = np.arange(0.0, 24.0 + 1e-9, 0.2)
d_cis = cis.run(weak, t_weak)["dipole"]
d_singles = frozen_singles_run(blocks, weak, t_weak)["dipole"]
dyn_dev = float(np.max(np.abs(d_cis - d_singles)) / np.max(np.abs(d_cis)))
print(f"{cis.dim - 1} singles: off-diagonal difference {offdiag:.1e} of ||F|| = {fock_norm:.1e}; "
      f"dipole dynamics {dyn_dev:.1e}")

one = TDCASSCF(sp20, (0,))
hf_pair = one.ground_state()
t_tdhf = np.arange(0.0, 24.0 + 1e-9, 0.4)
tdhf_rows = []
for n_steps in (2, 4, 8):
    d_cas = one.propagate(hf_pair, weak, t_tdhf, steps=n_steps, norm_balance=False)["dipole"]
    d_tdhf = tdhf_pair(sp20, hf_pair.orbitals[0], weak, t_tdhf, steps=n_steps)["dipole"]
    tdhf_rows.append((n_steps, float(np.max(np.abs(d_cas - d_tdhf)))))
    print(f"one orbital, {n_steps} steps per 0.4 a.u.: TD-CASSCF against TDHF {tdhf_rows[-1][1]:.1e}")
print(f"CAS(2,1) ground state {hf_pair.info['energy']:.10f}, hartree_fock {he20.total_energy:.10f}")

# %% [markdown]
# ## 3. Ionization: the norm balance
#
# With an absorbing potential $-iW(r)$ the norm can only fall, $d\langle\Psi|\Psi\rangle/dt = -2\langle\Psi|W(r_1) +
# W(r_2)|\Psi\rangle \le 0$, and $1 - \|\Psi\|^2$ is the ionization. The scheme keeps this only to its order: the
# Löwdin re-orthonormalization of the orbitals after each step turns the scheme's local error into norm, and in the
# independent-code runs of 2026-11-03 the norm of helium's CAS(2,5) rose above 1 (by $7\times10^{-5}$), so that
# $1 - $ norm came out negative. `propagate` closes the balance after every step (`norm_balance=True`, the default):
# $C$ is scaled to the norm before the step minus what the absorber took (a Runge-Kutta quadrature of the rate, never
# negative). The norm never rises, $1 - $ norm equals the absorbed norm, and the correction summed over the run
# (`norm_drift`) measures the step's error.
#
# Helium (Hartree-Fock grid to 20 bohr, $L = 2$, a quadratic absorber from 12 bohr) in a two-cycle pulse at
# $\omega = 0.3$ a.u. and $E_0 = 0.1$ a.u. ($3.5\times10^{14}$ W/cm²), CAS(2,2), with and without the balance, and the
# balanced run at half the step (in the figure the two balanced runs lie on top of each other).
#
# A step evaluates the right-hand side four times, each with the $n^2$ pair potentials of the orbitals, so the cost
# grows steeply with $n$. The library documents about 12 ms per step for this CAS(2,2) on one thread, and about 0.13 s
# for CAS(2,5) at $L = 3$ on 40 bohr (the **Cost** paragraph of `ultrafastq.manybody.tdcasscf`). The runs below print
# their own time per step.

# %%
absorbing = PartialWaveSpace(he20, L, cap=(12.0, 5e-3, 2))
cas22 = TDCASSCF(absorbing, (0, 0))
g22 = cas22.ground_state(tol=1e-11, res_tol=1e-7)
strong = LibraryPulse(0.1, 0.3, 2.0)
t_out = np.arange(0.0, 50.0 + 1e-9, 0.5)
runs = {}
for name, n_steps, balance in (("balanced, dt 0.1", 5, True), ("unbalanced, dt 0.1", 5, False),
                               ("balanced, dt 0.05", 10, True)):
    t0 = time.perf_counter()
    runs[name] = cas22.propagate(g22, strong, t_out, steps=n_steps, norm_balance=balance)
    sec = time.perf_counter() - t0
    r = runs[name]
    print(f"{name:19s}: max(norm) - 1 = {r['norm'].max() - 1:+.1e}, 1 - norm = {1 - r['norm'][-1]:.4e}, "
          f"absorbed {r['absorbed'][-1]:.4e}, drift {r['norm_drift'][-1]:.1e} "
          f"({sec:.0f} s, {1e3 * sec / (n_steps * (t_out.size - 1)):.0f} ms per step)")

fig, ax = plt.subplots()
for name, r in runs.items():
    ax.plot(r["t"], r["norm"] - 1, label=name)
ax.axhline(0.0, color="k", lw=0.8)
ax.set(xlabel="time (a.u.)", ylabel="norm - 1", title="CAS(2,2) helium with an absorber")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. A step too long is refused
#
# The scheme treats $h_0$ exactly, but the mean field and the CI coupling enter its four stages explicitly, so the step
# has a stability limit. On this graded grid a step of about 1 a.u. is beyond it: one step multiplies the norm by
# more than a hundred. The state must stay finite, and its norm (from the
# orbitals' overlaps, before the Löwdin correction) may not rise by more than `max_norm_rise`, 1 % by default. The
# exact norm can only fall, and the scheme's own rise at the records' steps ($dt \le 0.2$) is below $10^{-4}$. A step
# that fails the check stops the run with a `ValueError` naming the step and $dt$. Before that release the norm balance
# scaled the blown-up state back, the next step overflowed, and the run ended in "SVD did not converge".
#
# Here the pulse of section 3 runs on 21 output times over its 41.9 a.u., first with 2 steps per interval
# ($dt = 1.05$), then with 20 ($dt = 0.105$).

# %%
t_coarse = np.linspace(0.0, 41.9, 21)
try:
    cas22.propagate(g22, strong, t_coarse, steps=2)                                 # dt = 1.05
    refused = ""
except ValueError as exc:
    refused = str(exc)
print(textwrap.fill("dt = 1.05: " + refused, 110))
t0 = time.perf_counter()
stable = cas22.propagate(g22, strong, t_coarse, steps=20)                           # dt = 0.105
print(f"dt = 0.105: max(norm) - 1 = {stable['norm'].max() - 1:+.1e}, absorbed {stable['absorbed'][-1]:.4e}, "
      f"drift {stable['norm_drift'][-1]:.1e} ({time.perf_counter() - t0:.0f} s)")

# %% [markdown]
# ## 5. The modes a step resolves, and the weakest orbital
#
# Two conditions bound the step (the **Stability** paragraph of `ultrafastq.manybody.tdcasscf`). The graded grid has
# eigenmodes of $h_0$ up to $10^7$ hartree, and at every step some of them turn by a multiple of $2\pi$; there the
# fourth-order scheme aliases their coupling to the mean field of a weakly occupied natural orbital, which carries
# $C^{-1}$, and the orbitals' overlap grows whatever the step. A step therefore keeps the orbitals on the eigenmodes
# with $E\,dt \le$ `theta_max` (3 by default), a cutoff that converges with the step. And the stages are explicit in
# the mean field: `step_bound` estimates the largest rate at which it answers and the step that follows it. A run whose
# step leaves the orbitals' orthonormality by more than `max_defect` ($10^{-3}$) is stopped by name.
#
# Three s orbitals (the weakest natural occupation $1.3\times10^{-4}$), without a field: on the resolved modes the
# state stays stationary; on every mode of the grid (`theta_max=None`) the same step is stopped. CAS(2,2) of section
# 3, whose weakest occupation is $8\times10^{-3}$, allows a step three times longer.

# %%
s_waves = PartialWaveSpace(he20, 0)
three_s = TDCASSCF(s_waves, (0, 0, 0))
g3 = three_s.ground_state(tol=1e-13, res_tol=1e-10)
t_free = np.arange(0.0, 12.0 + 1e-9, 0.5)
free = three_s.propagate(g3, lambda x: 0.0, t_free, steps=10)                      # dt = 0.05
drift = three_s.energy(free["state"].orbitals, free["state"].C) - g3.info["energy"]
b3, b2 = free["step_bound"], cas22.step_bound(g22.orbitals, g22.C)
print(f"three s orbitals, occupations {', '.join(f'{x:.1e}' for x in g3.info['occupations'])}")
print(f"resolved modes (E <= {b3['e_cut']:.0f} hartree): energy change {drift:+.1e} hartree over {t_free[-1]:.0f} a.u., "
      f"largest defect {free['defect'].max():.1e}, norm removed at the start {b3['norm_removed']:.1e}")
print(f"step bound: rate {b3['rate']:.0f} per a.u., dt_max {b3['dt_max']:.2f} a.u.; CAS(2,2): rate {b2['rate']:.1f}, "
      f"dt_max {b2['dt_max']:.2f} a.u.")
try:
    TDCASSCF(s_waves, (0, 0, 0), theta_max=None).propagate(g3, lambda x: 0.0, t_free, steps=10)
    stopped = ""
except ValueError as exc:
    stopped = str(exc)
print(textwrap.fill("every mode of the grid: " + stopped, 110))

# %% [markdown]
# ## 6. Checkpoints
#
# A long run (CAS(2,9) of helium in a strong pulse takes longer than a cluster's six-day limit)
# writes its state and records to a checkpoint every few output intervals (`checkpoint=path`, written atomically) and
# continues from it (`restart=True`), to the last bit. Here a run stops halfway and a second call finishes it.

# %%
path = os.path.join(os.getcwd(), "cas22_checkpoint.npz")
whole = runs["balanced, dt 0.1"]
cas22.propagate(g22, strong, t_out[:51], steps=5, checkpoint=path, checkpoint_every=10)        # the first half
resumed = cas22.propagate(g22, strong, t_out, steps=5, checkpoint=path, checkpoint_every=10, restart=True)
same = all(np.array_equal(whole[k], resumed[k]) for k in ("dipole", "norm", "absorbed", "occupations"))
print(f"checkpoint written at t = {t_out[50]:.1f} a.u.; resumed run identical to the uninterrupted one: {same}")

# %% [markdown]
# ## Checks
#
# The ladder variational and falling toward the exact energy, CAS(2,5) within 7 mhartree of it and its polarizability
# within 0.1 % of the exact one; CAS(2,1) the Hartree-Fock energy; the singles identity (cell tdcasscf-singles-tdcis) to round-off; the TDHF
# identity falling with the step at fourth order; the balanced norm never above 1 and $1 - $ norm the absorbed norm,
# converged in the step to 1 %; the unbalanced run rising above 1; the step of 1.05 a.u. refused by name at its first
# step, and the same run at 0.105 a.u. finite with its norm never above 1; the three s orbitals stationary on the
# resolved modes and stopped on every mode of the grid, their step bound below that of CAS(2,2); the resumed run bit
# for bit.

# %%
energies = [E for _, E, *_ in ladder]
assert all(E > HELIUM_EXACT for E in energies) and energies[0] > energies[1] > energies[2]
assert energies[2] - HELIUM_EXACT < 7e-3 and abs(ladder[2][2] / ALPHA_EXACT - 1) < 1e-3
assert abs(energies[0] - he40.total_energy) < 1e-8 and abs(hf_pair.info["energy"] - he20.total_energy) < 1e-8
assert offdiag < 1e-16 and dyn_dev < 1e-7
assert tdhf_rows[0][1] / tdhf_rows[2][1] > 100 and tdhf_rows[2][1] < 1e-6
bal, unbal, fine = runs["balanced, dt 0.1"], runs["unbalanced, dt 0.1"], runs["balanced, dt 0.05"]
assert bal["norm"].max() <= 1 + 1e-12 and np.all(np.diff(bal["norm"]) <= 1e-15)
assert abs((1 - bal["norm"][-1]) - bal["absorbed"][-1]) < 1e-10
assert unbal["norm"].max() > 1 + 1e-7
assert abs(fine["absorbed"][-1] / bal["absorbed"][-1] - 1) < 0.01
assert refused.startswith("TDCASSCF.propagate: step 1 (t = 0 to 1.0475, dt = 1.0475) is unstable: the norm rose")
assert np.all(np.isfinite(stable["occupations"])) and stable["norm"].max() <= 1 + 1e-12
assert abs(drift) < 1e-5 and free["defect"].max() < 1e-3 and b3["norm_removed"] < 1e-6
assert "the orbitals left orthonormality" in stopped and "max_defect = 0.001" in stopped and "theta_max" in stopped
assert 0.05 < b3["dt_max"] < 0.1 < b2["dt_max"]
assert same
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - TD-CASSCF moves the orbitals and keeps all configurations of the active pair: CAS(2,5) recovers 85 % of helium's
#   correlation energy and its polarizability to 0.02 %.
# - It reduces to TDCIS (frozen orbitals with their singles) and to TDHF (one orbital): cell tdcasscf-singles-tdcis.
# - With an absorber the norm balance makes $1 - $ norm the ionization; checkpoints make long runs resumable.
# - A step costs about 12 ms for this CAS(2,2) and about 0.13 s for CAS(2,5) at $L = 3$ on 40 bohr. A step keeps the
# eigenmodes it resolves; one too long for the weakest natural orbital stops the run with a message naming the step,
# $dt$ and the bound.
# - Open: the strong-field ladder up to CAS(2,9) (its comparison with CAS(2,5) within 1 dB) is a requested long run
# (`docs/long_runs/requested/specification.md`), and the comparison with tRecX's haCC helium needs data its authors
# hold; do not read the numbers above as those.
# - Next: molecules, starting with the one-electron H$_2^+$ (10.12).
