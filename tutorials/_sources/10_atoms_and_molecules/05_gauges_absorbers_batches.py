# %% [markdown]
# The same physics can be written in two gauges. In the **length gauge** the field enters as $E(t)\,z$; in the
# **velocity gauge** as $A(t)\,p_z$, with $A(t) = -\int_0^t E\,dt'$. Exact solutions agree; numerical ones agree
# only when each is converged, and the two gauges converge differently. The outgoing electron must leave the grid
# without reflection: by an **absorbing potential** (Qprop's $-i\,a\,((r - r_{\rm abs})/w)^{16}$, the default of
# `TDSE3D`) or by **exterior complex scaling** (irECS, which rotates the radius into the complex plane beyond $R_0$).
# And many shots of one atom (the nodes of an intensity average, the shots of a quantum driver) can share one grid and
# run together as a **batch**. This notebook shows each of these, with the checks that tell when they are right.
#
# **You will learn**
# - that the two gauges give one atom (depletion, acceleration), and why `auto_grid(gauge="velocity")` halves the step;
# - the compiled velocity-gauge kernel and its two references (bit for bit and $10^{-13}$);
# - irECS: exact bound states and reflection-free absorption with a tenth of the radial points;
# - batches on numba (`run_batch`) and in an array namespace (`run_batch_xp` with numpy; CuPy on a GPU);
# - checkpointed segments and the content-keyed run store.
#
# Library modules used: `ultrafastq.tdse3d` (`solver`, `propagate`, `rules`, `irecs`, `batch`, `xp_batch`, `store`),
# `ultrafastq.media.tdse3d`, `ultrafastq.numerics.spectra`, `ultrafastq.viz`.

# %%
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.numerics.spectra import spectrum_from_acceleration
from ultrafastq.tdse3d import TDSE3D, Coulomb, LibraryPulse, auto_grid
from ultrafastq.utils import intensity_wcm2_to_E0_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Length and velocity gauge
#
# Hydrogen in two cycles of 800-nm light at $10^{14}$ W/cm², $l_{\max} = 20$, run in both gauges. The ground-state
# depletion is taken at the end of the pulse, where $A = 0$ and the two gauges describe the same state; the Ehrenfest
# acceleration $-\langle\cos\theta\,dV/dr\rangle - E(t)$ is gauge invariant at every time. At $\Delta t = 0.025$ a.u.
# the two agree, in the spectrum down to a millionth of the plateau. At $\Delta t = 0.05$, the step of the length
# gauge, the velocity gauge's split step leaves a
# broadband floor in the acceleration (it comes from the stiff $l(l+1)/r$ terms near the origin, which the length
# gauge does not couple to the field): 30 dB above the converged spectrum, enough to hide a cutoff. `auto_grid`
# encodes the rule.

# %%
pulse = LibraryPulse(intensity_wcm2_to_E0_au(1e14), 0.057, 2.0)
kw = dict(l_max=20, dr=0.1, r_abs=50.0, width=20.0)
runs, seconds = {}, {}
for gauge, dt in (("length", 0.025), ("velocity", 0.025), ("velocity", 0.05)):
    t0 = time.perf_counter()
    runs[(gauge, dt)] = TDSE3D(Coulomb(1.0), gauge=gauge, **kw).run(pulse, dt=dt, pts_per_cycle=220)
    seconds[(gauge, dt)] = time.perf_counter() - t0
ref = runs[("length", 0.025)]
for key, r in runs.items():
    d_dep = r["ground_state_depletion"] / ref["ground_state_depletion"] - 1
    rms = float(np.sqrt(np.mean((r["acceleration"] - ref["acceleration"]) ** 2)))
    print(f"{key[0]:8s} dt {key[1]:5.3f}: depletion {r['ground_state_depletion']:.6f} ({d_dep:+.1e}), "
          f"acceleration rms difference {rms:.1e} a.u., {seconds[key]:.0f} s")
print("auto_grid dt: length", auto_grid(1e14)["dt"], "velocity", auto_grid(1e14, gauge="velocity")["dt"])

# %% [markdown]
# The engine of these runs as its card: hydrogen in the 3D TDSE `TDSE3D` (length gauge, $l_{\max} = 20$, a 0.1-bohr
# grid), with its grid and the absorber in the inset: the imaginary potential from 50 bohr over 20 bohr, which the
# runs of this notebook compare with exterior complex scaling (§3).

# %%
viz.draw(TDSE3D(Coulomb(1.0), gauge="length", **kw))

# %%
fig, ax = plt.subplots()
floor = {}
for key, r in runs.items():
    sp = spectrum_from_acceleration(r["t"], r["acceleration"], 0.057)
    h, S = sp["harmonics"], sp["spectrum"]
    plateau = np.median(S[(h > 11) & (h < 17)])
    floor[key] = float(np.median(S[(h > 40) & (h < 100)]) / plateau)
    sel = (h > 0.5) & (h < 100)
    ax.semilogy(h[sel], S[sel] / plateau, lw=0.8, label=f"{key[0]} gauge, dt = {key[1]}")
ax.set(xlabel="harmonic order", ylabel="spectrum / plateau (H11-H17)", ylim=(1e-12, 1e3),
       title="Both gauges; the velocity gauge needs half the step")
ax.legend(loc="upper right")
fig.tight_layout()
print({f"{k[0]} {k[1]}": f"{10 * np.log10(v):.0f} dB" for k, v in floor.items()}, "(H40-H100 against the plateau)")

# %% [markdown]
# ## 2. The velocity kernel
#
# The velocity gauge's step on the pairs $(l, l+1)$ (exact rotations of the angular part around a Crank-Nicolson
# step of the derivative) has three implementations: the compiled kernel, which shares the work of
# the two even sub-steps (`backend="numba"`), the plain compiled kernel (`"numba-reference"`), and a numpy
# reference. The first two must agree bit for bit; numpy to round-off. On one thread the shared kernel was measured
# 1.11 times faster than the plain one at $l_{\max} = 60$ (record `tdse3d_kernels_and_fields`): the velocity gauge at
# the cost of the length gauge is not reached, since every step needs the rotations and a banded factor for each
# pair, both set by $A(t)$. Twenty random steps check the equality.

# %%
from ultrafastq.tdse3d import RadialGrid
from ultrafastq.tdse3d.propagate import VelocityPairs, coupling_coefficients

g = RadialGrid(0.1, 60.0)
lv = np.arange(0, 21)
pairs = VelocityPairs(g, lv, coupling_coefficients(21, 0)[:20])
rng = np.random.default_rng(0)
phi0 = (rng.normal(size=(lv.size, g.n)) + 1j * rng.normal(size=(lv.size, g.n))) * np.exp(-g.r / 10)[None, :]
states = {}
for backend in ("numba", "numba-reference", "numpy"):
    phi = phi0.copy()
    for k in range(20):
        pairs.step(phi, 0.3 * np.sin(0.1 * k), 0.05, backend=backend)
    states[backend] = phi
identical = bool(np.array_equal(states["numba"], states["numba-reference"]))
dev_numpy = float(np.abs(states["numba"] - states["numpy"]).max() / np.abs(states["numpy"]).max())
print(f"fast kernel bit for bit the reference kernel: {identical}; against numpy {dev_numpy:.1e}")

# %% [markdown]
# ## 3. Exterior complex scaling
#
# Beyond $R_0$ the radius continues as $z = R_0 + e^{i\theta}(r - R_0)$: an outgoing wave $e^{ikr}$ becomes
# $e^{ik\cos\theta\,(r-R_0)}e^{-k\sin\theta\,(r-R_0)}$ and decays, while every bound state and every observable inside
# $R_0$ stays as it was. The last element reaches to infinity with Laguerre functions (infinite-range ECS, Scrinzi,
# Phys. Rev. A 81, 053845 (2010)). irECS needs the velocity gauge (the length-gauge potential $E\,z$ grows without
# bound). Two checks: the hydrogen levels of the scaled Hamiltonian at two scaling angles, and a wave packet with
# momentum 1 a.u. leaving a 20-bohr inner region, against a 200-bohr box that keeps it.

# %%
from ultrafastq.tdse3d import graded_elements
from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom

inner = graded_elements(20.0, inner=2.0, h_inner=0.5, h_outer=2.0)
level_err = 0.0
for theta_s in (0.3, 0.5):
    atom = ECSVelocityAtom(basis=ECSRadialBasis(inner, order=8, R0=20.0, theta=theta_s, n_inf=20, alpha=0.5),
                           l_max=1, n_bound=4)
    for l in (0, 1):
        Eb, _ = atom.bound[l]
        level_err = max(level_err, float(np.max(np.abs(Eb - (-0.5 / np.arange(l + 1, l + 1 + len(Eb)) ** 2)))))
print(f"irECS levels n = 1-4 (l = 0, 1) at theta = 0.3 and 0.5: largest error {level_err:.1e} hartree")


def packet(r):
    return r * np.exp(-((r - 8.0) ** 2) / 4.0) * np.exp(1j * r)       # outgoing, centred at 8 bohr


big = np.concatenate([inner, 20.0 + np.arange(1, 181)])
free = {}
for name, basis in (("200-bohr box", ECSRadialBasis(big, order=8, R0=20.0)),
                    ("irECS", ECSRadialBasis(inner, order=8, R0=20.0, theta=0.4, n_inf=40, alpha=0.5))):
    atom = ECSVelocityAtom(basis=basis, l_max=1, n_bound=0)
    phi_init = atom.state_from_function(packet, 1)
    phi_init /= np.sqrt(np.sum(np.abs(phi_init) ** 2))
    free[name] = (atom.evolve_free(phi_init, 40.0, dt=0.05, n_out=8), basis)
(bx, bb), (ec, be) = free["200-bohr box"], free["irECS"]
packet_dev = float(np.max(np.abs(ec["phi"][:, be.inner] - bx["phi"][:, bb.inner])))
print(f"{be.n} radial points against {bb.n}: inner wave functions differ by at most {packet_dev:.1e}")

fig, ax = plt.subplots()
ax.plot(bx["t"], bx["norm_inner"], label=f"200-bohr box ({bb.n} points)")
ax.plot(ec["t"], ec["norm_inner"], "--", label=f"irECS at 20 bohr ({be.n} points)")
ax.set(xlabel="time (a.u.)", ylabel="norm inside 20 bohr", title="A wave packet leaves without reflection")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Batches: numba and the numpy namespace
#
# Shots that share the grid, the potential and the time grid propagate as one array $\varphi[s, l, j]$.
# `run_batch` (numba) does the same arithmetic as single runs, so it reproduces them bit for bit. `run_batch_xp`
# writes the scheme with array operations only, so that the same code runs on numpy here and on CuPy on a GPU
# (`xp="cupy"`): the tridiagonal Crank-Nicolson systems are solved by parallel cyclic reduction (`PCRSolver`), whose
# elimination factors are computed once and whose residual is checked when it is built. The medium's
# `response_batch` uses the batch for the members of an intensity band.

# %%
from ultrafastq.tdse3d import array_namespace, run_batch_xp
from ultrafastq.tdse3d.batch import run_batch

small = TDSE3D(Coulomb(1.0), l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2)
shots = [LibraryPulse(E0, 0.114, 1) for E0 in (0.03, 0.06, 0.09)]
single = [small.run(p, dt=0.05, pts_per_cycle=40) for p in shots]
batch = run_batch(small, shots, dt=0.05, pts_per_cycle=40)
xbatch = run_batch_xp(small, shots, dt=0.05, pts_per_cycle=40, xp="numpy")
dev_batch = max(float(np.max(np.abs(a["acceleration"] - b["acceleration"]))) for a, b in zip(single, batch))
dev_xp = max(float(np.max(np.abs(a["acceleration"] - b["acceleration"])) / np.max(np.abs(a["acceleration"])))
             for a, b in zip(batch, xbatch))
print(f"numba batch against single runs: {dev_batch:.1e}; numpy namespace against numba: {dev_xp:.1e}")
print(f"cyclic reduction residual {xbatch[0]['pcr_residual']:.1e}; back-end {xbatch[0]['backend']}")
print("depletions of the three shots:", [round(r["ground_state_depletion"], 6) for r in xbatch])
try:
    array_namespace("cupy")
except ImportError as missing:
    print("xp='cupy':", missing)

# %% [markdown]
# ## 5. Checkpoints and the run store
#
# Long runs on a cluster are cut into segments: `run(..., stop_after=k)` returns a checkpoint after $k$ output samples,
# and `run(..., resume=checkpoint)` continues it; the result is that of the uninterrupted run, bit for bit
# (`tdse3d.checkpoint.save_checkpoint` writes one to disk). The run store keys a run by the SHA-256 of its full
# specification (potential, pulse, grid, gauge, step, sampling, library version) and keeps its time series; a medium
# given a `store` looks a run up before computing it.

# %%
whole = small.run(shots[1], dt=0.05, pts_per_cycle=40)
part = small.run(shots[1], dt=0.05, pts_per_cycle=40, stop_after=15)
rest = small.run(shots[1], dt=0.05, pts_per_cycle=40, resume=part)
segmented_same = all(np.array_equal(whole[k], rest[k]) for k in ("dipole", "acceleration", "norm", "phi"))
print(f"checkpoint after {part['next_sample']} of {whole['t'].size} samples; resumed run identical: {segmented_same}")

from ultrafastq.media import TDSEAtom3D
from ultrafastq.tdse3d import RunStore

store_dir = os.path.join(os.getcwd(), "tdse3d_store")                 # the notebook's scratch directory
medium = TDSEAtom3D(grid={"l_max": 8, "dr": 0.2, "r_abs": 30.0, "width": 15.0, "dt": 0.05}, store=store_dir)
timings, responses = [], []
for _ in range(2):
    t0 = time.perf_counter()
    responses.append(medium.response(0.06, 0.114, n_cycles=2.0))
    timings.append(time.perf_counter() - t0)
stored_keys = RunStore(store_dir).keys()
same_response = bool(np.array_equal(responses[0]["acceleration"], responses[1]["acceleration"]))
print(f"first call {timings[0]:.2f} s (computed), second {timings[1]:.3f} s (read); identical: {same_response}; "
      f"{len(stored_keys)} run(s) in the store, key {stored_keys[0][:16]}...")

# %% [markdown]
# ## Checks
#
# Gauge invariance at $\Delta t = 0.025$ (depletion $10^{-3}$, acceleration rms $10^{-5}$ a.u.); the velocity gauge's
# floor at $\Delta t = 0.05$ at least 100 times its converged level; the kernels bit for bit and within $10^{-13}$;
# irECS levels within $10^{-9}$ and the packet within $10^{-7}$ of the large box; batches exact and within
# $10^{-12}$; checkpointed and stored runs identical to fresh ones.

# %%
v25, v50 = runs[("velocity", 0.025)], runs[("velocity", 0.05)]
assert abs(v25["ground_state_depletion"] / ref["ground_state_depletion"] - 1) < 1e-3
assert np.sqrt(np.mean((v25["acceleration"] - ref["acceleration"]) ** 2)) < 1e-5
assert floor[("velocity", 0.05)] > 100 * floor[("velocity", 0.025)]
assert auto_grid(1e14, gauge="velocity")["dt"] == 0.5 * auto_grid(1e14)["dt"]
assert identical and dev_numpy < 1e-13
assert level_err < 1e-9 and packet_dev < 1e-7 and be.n < bb.n / 5
assert dev_batch == 0.0 and dev_xp < 1e-12 and xbatch[0]["pcr_residual"] < 1e-13
assert segmented_same and same_response and len(stored_keys) == 1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Length and velocity gauges give one atom once each is converged; the velocity gauge needs half the step here
#   (`auto_grid(gauge="velocity")`), and with deep model cores (argon, xenon) even smaller ones, which is why the
#   library runs model atoms in the length gauge.
# - irECS absorbs without reflection on a tenth of the radial points; the length-gauge runs use Qprop's absorber.
# - Batches run many shots of one grid at once, on numba or in any array namespace (numpy here, CuPy on a GPU, a task
# of the requested long runs).
# - Checkpoints and the run store make long and repeated runs cheap and reproducible.
# - Next: beyond the dipole approximation (10.6). Fields of any polarization and two-colour selection rules in 3D:
#   [chapter 9](../09_structured_and_chiral_fields/README.md).
