# %% [markdown]
# Selection rules are design tools. The colours and polarizations of a field decide which harmonic lines exist and
# with which polarization (notebooks 9.1-9.4); the quantum state of a driver mode decides how strongly the forbidden
# lines are reopened (notebooks 9.10-9.12). This notebook turns those results around: from a target to the field or the
# squeezing that realizes it. `ultrafastq.optimize` provides a bounded global optimizer (`optimize_design`, differential
# evolution, deterministic for a fixed seed), two-objective trade-off scans (`pareto_front`) and local robustness
# curves (`sensitivity_scan`); every design below is checked against a closed form or an independent evaluation.
#
# **You will learn**
# - how to search the colours and helicities of a field for a prescribed comb, with the exact selection-rule engine and
#   the symmetry-group engine;
# - how to design the squeezing of a driver mode for a target leak, activation or Stokes anisotropy, and how robust the
#   design is;
# - the brightness ceiling of fluctuation-induced effects as a Pareto front;
# - how to choose the squeezing angle that darkens or brightens a forbidden harmonic of hydrogen.
#
# Library modules used: `ultrafastq.optimize`, `ultrafastq.symmetry`, `ultrafastq.chiral_qhhg`,
# `ultrafastq.qhhg.noise_symmetry_breaking`, `ultrafastq.tdse3d`, `ultrafastq.viz`.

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
# ## 1. Which field makes the comb I want?
#
# Target: harmonics 13 and 15 circularly polarized with opposite helicities, 12 and 14 absent. The candidates are pairs of
# colours $m_1\omega$, $m_2\omega$ up to the third harmonic, counter-rotating, co-rotating or linearly polarized along
# orthogonal axes. `dynamical_symmetry_group` gives the group of each and a short helper the allowed polarization of every
# order, as in notebook 9.1. For the circular candidates `symmetry_from_field` gives the same rules exactly, from the
# photon-number lattice, as an independent check. (For the orthogonal linear candidates the group engine gives the
# direction of each harmonic: $\omega$ along $x$ with $2\omega$ along $y$ keeps the
# mirror $x \to -x$ with a half-period shift and emits linear harmonics, $\omega$ along $x$ with $3\omega$ along $y$ keeps
# no mirror and its odd harmonics are elliptical, "2D".) The group search must contain the symmetries it should find: counter-rotating coprime colours $m_1, m_2$ have a rotation by
# $2\pi/(m_1 + m_2)$ with a time shift in multiples of $T/(m_1 + m_2)$, so rotations up to 6-fold and time shifts in
# sixtieths of a period cover every candidate here (the defaults, 12 and 24, lack the fifths of a period that the
# $2\omega$-$3\omega$ pair needs). A pair with a common factor, $2\omega$ and $4\omega$, is shown as well: its field repeats
# every half period, which forbids all odd orders; `symmetry_from_field` reports that time translation as
# `period_divisor` 2.

# %%
from itertools import permutations

from ultrafastq.symmetry import FieldComponent, dynamical_symmetry_group, selection_rules, symmetry_from_field

KW = dict(max_order=6, time_steps=60)
x, y, z = np.eye(3).astype(complex)
s_plus, s_minus = (x + 1j * y) / np.sqrt(2), (x - 1j * y) / np.sqrt(2)


def allowed(components, q_max=16):
    """{q: label} of the polarization an isotropic medium may emit at order q ('' if forbidden)."""
    group = dynamical_symmetry_group(components, **KW)
    out = {}
    for q in range(1, q_max + 1):
        A = np.vstack([g["R"] - np.exp(2j * np.pi * q * g["tau"]) * np.eye(3) for g in group])
        _, s, vh = np.linalg.svd(A)
        basis = vh[int(np.sum(s > 1e-8)):].conj().T
        if basis.shape[1] == 1:
            v = basis[:, 0]
            out[q] = "s+" if abs(abs(np.vdot(s_plus, v)) - 1) < 1e-9 else ("s-" if abs(abs(np.vdot(s_minus, v)) - 1) < 1e-9 else "lin")
        else:
            out[q] = {0: "", 2: "2D", 3: "3D"}[basis.shape[1]]
    return out


LABEL = {+1: "s+", -1: "s-", 0: "lin", None: "2D"}


def exact_rules(components, q_max=16):
    """{q: label} from the photon-number lattice of symmetry_from_field ('' if forbidden)."""
    hel = selection_rules(symmetry_from_field(components), q_max)["helicity"]
    return {q: LABEL[hel[q]] if q in hel else "" for q in range(1, q_max + 1)}


def meets_spec(rule):
    return rule[12] == "" and rule[14] == "" and {rule[13], rule[15]} == {"s+", "s-"}


candidates = {}
for m1, m2 in permutations(range(1, 4), 2):
    if m1 < m2:
        candidates[f"{m1}w(+) {m2}w(-)"] = ([(m1, s_plus), (m2, s_minus)], [FieldComponent(m1, +1), FieldComponent(m2, -1)])
        candidates[f"{m1}w(-) {m2}w(+)"] = ([(m1, s_minus), (m2, s_plus)], [FieldComponent(m1, -1), FieldComponent(m2, +1)])
        candidates[f"{m1}w(+) {m2}w(+)"] = ([(m1, s_plus), (m2, s_plus)], [FieldComponent(m1, +1), FieldComponent(m2, +1)])
        candidates[f"{m1}w x {m2}w y"] = ([(m1, x), (m2, y)], [FieldComponent(m1, 0), FieldComponent(m2, 0)])
designs = {name: allowed(vecs) for name, (vecs, _) in candidates.items()}
winners = [name for name, rule in designs.items() if meets_spec(rule)]
circular = [name for name in candidates if " y" not in name]
exact = {name: exact_rules(candidates[name][1]) for name in circular}
winners_exact = [name for name in circular if meets_spec(exact[name])]
engines_agree = all(exact[name] == designs[name] for name in circular)
pair_24 = symmetry_from_field([FieldComponent(2, +1), FieldComponent(4, -1)])
designs["2w(+) 4w(-)"] = allowed([(2, s_plus), (4, s_minus)])
exact["2w(+) 4w(-)"] = exact_rules([FieldComponent(2, +1), FieldComponent(4, -1)])
print(f"{len(candidates)} candidate fields; meeting the specification: {winners} (exact rules: {winners_exact}); "
      f"the engines agree on every order of the {len(circular)} circular candidates: {engines_agree}")
for name in winners + ["1w(+) 2w(-)", "2w(+) 3w(-)", "1w x 2w y", "1w x 3w y", "2w(+) 4w(-)"]:
    print(f"  {name:13s} q = 1..16: " + " ".join(designs[name][q] or "." for q in range(1, 17)))
print(f"2w(+) 4w(-): C_{pair_24.order} with the time translation T/{pair_24.period_divisor()}; exact rules agree: "
      f"{exact['2w(+) 4w(-)'] == designs['2w(+) 4w(-)']}")

# %% [markdown]
# Counter-rotating $\omega$ and $3\omega$ (or its mirror image) is the answer: its four-fold symmetry allows only
# $q = 4k \pm 1$, with H13 rotating like $\omega$ and H15 against it. The familiar $\omega$-$2\omega$ field fails
# because it allows H14; $2\omega$-$4\omega$ is the $\omega$-$2\omega$ trefoil of a doubled frequency and has no odd
# orders at all.
#
# The winner as the `selection_rules` view draws it from `symmetry_from_field`: $C_4$, the orders $4k + 1$ with the
# helicity of $\omega$ and $4k - 1$ with that of $3\omega$, so H13 and H15 rotate against each other and H12 and H14
# are absent.

# %%
viz.mechanism(symmetry_from_field([FieldComponent(1, +1), FieldComponent(3, -1)]), "selection_rules", n_max=16)

# %% [markdown]
# ## 2. Dialing the forbidden lines: a target leak
#
# In the bicircular model of notebook 9.11 the $3n$ lines leak $\kappa v$ with $v = (\sinh^2 r + \tfrac12)/\bar n$. Which
# squeezing puts the leak at $v = 0.02$ for $\bar n = 50$? `optimize_design` maximizes a function of named parameters within
# bounds; here minus the squared miss. The closed form is $r^* = \operatorname{arsinh}\sqrt{v\bar n - 1/2}$.
# `sensitivity_scan` then shows how sharply the design depends on $r$: its curvature around the optimum.

# %%
from ultrafastq.chiral_qhhg import asymmetry_variance
from ultrafastq.optimize import optimize_design, sensitivity_scan


def leak_miss(p):
    return -(asymmetry_variance(50.0, p["r"]) - 0.02) ** 2


leak = optimize_design(leak_miss, bounds={"r": (0.05, 2.0)}, seed=1, maxiter=25)
r_leak = leak["best_params"]["r"]
r_leak_exact = np.arcsinh(np.sqrt(0.02 * 50.0 - 0.5))
scan = sensitivity_scan(leak_miss, leak["best_params"], n_points=21, rel_span=0.2)
print(f"r* = {r_leak:.6f} after {leak['n_evaluations']} evaluations (closed form {r_leak_exact:.6f}); "
      f"v(r*) = {asymmetry_variance(50.0, r_leak):.6f}")
print(f"curvature of the objective at the optimum: {scan['scans']['r']['curvature']:.3e} "
      f"(a 1 % error in r moves v by {abs(asymmetry_variance(50.0, 1.01 * r_leak) - 0.02) / 0.02:.1%})")

# %% [markdown]
# ## 3. Activating a forbidden geometry by a factor 100
#
# For the circular driver with a squeezed orthogonal mode (notebook 9.10), find the squeezing that activates the
# forbidden yield a hundredfold at $\bar n = 100$. The objective is a Monte Carlo average; with a fixed seed it is a smooth,
# deterministic function of $r$ (common random numbers), which the optimizer handles. The design is then checked with
# independent seeds.

# %%
from ultrafastq.chiral_qhhg import forbidden_geometry_yield

LN100 = np.log(100.0)


def ln_activation(r, n_bar, seed):
    return forbidden_geometry_yield(n_bar, r_orth=r, rng=np.random.default_rng(seed))["log_enhancement"]


act = optimize_design(lambda p: -(ln_activation(p["r"], 100.0, 5) - LN100) ** 2, bounds={"r": (0.2, 2.0)},
                      seed=3, maxiter=12, popsize=6)
r_act = act["best_params"]["r"]
check = [ln_activation(r_act, 100.0, s) for s in (11, 12, 13)]
print(f"r* = {r_act:.4f}; ln(enhancement) with three independent seeds: {np.round(check, 3).tolist()} "
      f"(target ln 100 = {LN100:.3f})")

# %% [markdown]
# ## 4. The brightness ceiling as a Pareto front
#
# Fluctuations act relative to the driver, so activation and brightness compete. `pareto_front(objective_a,
# objective_b, bounds, n_grid)` evaluates two objectives (both maximized) on a parameter grid and returns the
# non-dominated points. Here the parameters are the squeezing ($r \le 1.5$) and the brightness $\ln\bar n$; the two
# objectives are the activation and the brightness itself. Every optimal design uses the strongest squeezing, and the
# front shows the largest activation at each brightness. The grid brackets the brightness above which a hundredfold
# activation is out of reach with $r \le 1.5$; `optimize_design` then pins that ceiling down.

# %%
from ultrafastq.optimize import pareto_front

front = pareto_front(lambda p: ln_activation(p["r"], np.exp(p["ln_n"]), 6), lambda p: p["ln_n"],
                     bounds={"r": (0.0, 1.5), "ln_n": (np.log(25.0), np.log(3000.0))}, n_grid=10)
n_front = np.exp(front["pareto_b"])
print(f"{front['pareto_mask'].sum()} Pareto-optimal designs of {front['params'].shape[0]}; their squeezing: "
      f"{np.unique(np.round(front['pareto_params'][:, 0], 3)).tolist()}")
ceiling = n_front[front["pareto_a"] >= LN100].max()
above = n_front[front["pareto_a"] < LN100].min()
ceil = optimize_design(lambda p: -(ln_activation(1.5, np.exp(p["ln_n"]), 6) - LN100) ** 2,
                       bounds={"ln_n": (np.log(ceiling), np.log(above))}, seed=4, maxiter=12, popsize=6)
n_ceiling = np.exp(ceil["best_params"]["ln_n"])
print(f"on the grid, 100x is reached up to n = {ceiling:.0f} and missed from n = {above:.0f}; "
      f"the ceiling at r = 1.5: n = {n_ceiling:.0f}")

fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.semilogx(np.exp(front["params"][:, 1]), np.exp(front["values_a"]), ".", color="lightgrey", label="all designs")
ax.semilogx(n_front, np.exp(front["pareto_a"]), "o-", label="Pareto front")
ax.axhline(100, color="tab:red", ls="--", label="target 100x")
ax.axvline(n_ceiling, color="tab:red", lw=1, label=f"ceiling, n = {n_ceiling:.0f}")
ax.set(yscale="log", xlabel=r"driver brightness $\bar n$", ylabel="activation (yield / floor)",
       title=r"Activation against brightness, $r \leq 1.5$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. A target Stokes anisotropy
#
# For a $\sigma_+$ driver of $\bar n = 400$ with the $\sigma_-$ mode squeezed, the Husimi-ensemble ratio
# $\mathrm{Var}\,S_1/\mathrm{Var}\,S_2$ (notebook 9.11) has the closed form
# $[4\bar n s_x^2 + 2(s_x^2 + s_y^2)]/[4\bar n s_y^2 + 2(s_x^2 + s_y^2)]$, which tends to $e^{-2r}$ for a bright driver. The
# design target 0.25 needs $r = \ln 2$ in that limit and slightly more at finite $\bar n$; the sampled statistics of
# `stokes_statistics` confirm the design.

# %%
from ultrafastq.chiral_qhhg import stokes_statistics


def stokes_ratio(r, n_bar=400.0):
    sx2, sy2 = (np.exp(-2 * r) + 1) / 4, (np.exp(2 * r) + 1) / 4
    return (4 * n_bar * sx2 + 2 * (sx2 + sy2)) / (4 * n_bar * sy2 + 2 * (sx2 + sy2))


stokes_design = optimize_design(lambda p: -(stokes_ratio(p["r"]) - 0.25) ** 2, bounds={"r": (0.1, 1.5)}, seed=5)
r_st = stokes_design["best_params"]["r"]
sampled = stokes_statistics(20.0, r_minus=r_st, n_samples=400_000, rng=np.random.default_rng(31))
print(f"r* = {r_st:.5f} (bright limit ln 2 = {np.log(2):.5f}); closed-form ratio {stokes_ratio(r_st):.5f}; "
      f"sampled {sampled['var_S1'] / sampled['var_S2']:.4f}")

# %% [markdown]
# ## 6. Darkening or brightening a forbidden harmonic with the squeezing angle
#
# Notebook 9.12 showed that a squeezed $2\omega$ mode opens the even harmonics of hydrogen with a strength that depends on
# its squeezing angle $\theta$. A detector of the mode's state, or a source that should stay odd-only, wants the angle
# that minimizes (or maximizes) an even line. Two pairs of TDSE runs give $\chi_\pm$ at H4 (same settings as 9.12);
# `optimize_design` searches $\theta$; the closed form follows from the cross term
# $-2\sinh r\cosh r\,|\chi_+\chi_-|\cos(\theta - \arg\chi_+^*\chi_-)$: the minimum lies at $\theta = \arg(\chi_+^*\chi_-)$.

# %%
from ultrafastq.numerics.spectra import spectrum_from_acceleration
from ultrafastq.qhhg.noise_symmetry_breaking import chi_from_quadratures, forbidden_photons, mode_moments
from ultrafastq.tdse3d.pulses import TwoColourPulse
from ultrafastq.tdse3d.solver import TDSE3D

omega, E0, eps, q = 0.114, 0.05, 0.01, 4
solver = TDSE3D(l_max=16, dr=0.2, r_abs=40.0, width=20.0, n_bound=3, l_bound=2)


def h4_emission(e, phi):
    run = solver.run(TwoColourPulse(E0, omega, 6, eps=e, phi=phi, ramp_cycles=1.0), dt=0.05, pts_per_cycle=60, omega=omega)
    sp = spectrum_from_acceleration(run["t"], run["acceleration"], omega)
    return np.conj(np.asarray(sp["amplitude"])[int(np.argmin(np.abs(np.asarray(sp["harmonics"]) - q)))])


B_cos = (h4_emission(eps, 0.0) - h4_emission(-eps, 0.0)) / (2 * eps)
B_sin = (h4_emission(eps, -np.pi / 2) - h4_emission(-eps, -np.pi / 2)) / (2 * eps)
chi_p, chi_m = chi_from_quadratures(B_cos, B_sin)
r_sq = 1.0


def h4_photons(theta):
    return float(forbidden_photons(chi_p, chi_m, mode_moments("squeezed_vacuum", r=r_sq, theta=theta)))


dark = optimize_design(lambda p: -h4_photons(p["theta"]), bounds={"theta": (0.0, 2 * np.pi)}, seed=7)
bright = optimize_design(lambda p: h4_photons(p["theta"]), bounds={"theta": (0.0, 2 * np.pi)}, seed=7)
theta_dark_exact = np.angle(np.conj(chi_p) * chi_m) % (2 * np.pi)
thermal = float(forbidden_photons(chi_p, chi_m, mode_moments("thermal", n=np.sinh(r_sq) ** 2)))
print(f"|chi+| = {abs(chi_p):.4f}, |chi-| = {abs(chi_m):.4f}")
print(f"darkest angle {dark['best_params']['theta']:.5f} (closed form {theta_dark_exact:.5f}): H4 photons "
      f"{h4_photons(dark['best_params']['theta']):.4f}; brightest {bright['best_params']['theta']:.5f}: "
      f"{h4_photons(bright['best_params']['theta']):.4f}; thermal light of the same n: {thermal:.4f}")

# %% [markdown]
# ## Checks
#
# The comb search finds exactly the counter-rotating $\omega$-$3\omega$ pair and its mirror image, with the exact engine
# and the group engine agreeing on every order of the circular candidates; the orthogonal $\omega$-$2\omega$ field emits
# linear harmonics and the orthogonal $\omega$-$3\omega$ field elliptical odd ones; the $2\omega$-$4\omega$ pair has no odd
# orders; the leak design matches its closed form and the objective is curved
# downwards at the optimum; the activation design holds within 0.1 in $\ln$ for independent seeds; the Pareto front is
# monotonic, uses the strongest squeezing, and its ceiling lies between the grid points that bracket it; the Stokes design
# reaches 0.25 (closed form to $10^{-6}$, sampled within 2 %)
# with $r^* > \ln 2$; the darkest squeezing angle matches its closed form.

# %%
assert sorted(winners) == ["1w(+) 3w(-)", "1w(-) 3w(+)"] and winners_exact == winners and engines_agree
assert set(designs["1w x 2w y"].values()) == {"lin"} and set(designs["1w x 3w y"].values()) == {"2D", ""}
assert all(designs["2w(+) 4w(-)"][q] == "" for q in range(1, 17, 2)) and pair_24.period_divisor() == 2
assert exact["2w(+) 4w(-)"] == designs["2w(+) 4w(-)"]
assert abs(r_leak - r_leak_exact) < 1e-4 and scan["scans"]["r"]["curvature"] < 0
assert all(abs(c - LN100) < 0.1 for c in check)
assert np.all(np.diff(front["pareto_a"]) > 0) and np.all(np.diff(front["pareto_b"]) < 0)
assert np.allclose(front["pareto_params"][:, 0], 1.5)
assert ceiling <= n_ceiling <= above and abs(ln_activation(1.5, n_ceiling, 6) - LN100) < 1e-3
assert abs(stokes_ratio(r_st) - 0.25) < 1e-6 and r_st > np.log(2)
assert abs(sampled["var_S1"] / sampled["var_S2"] / stokes_ratio(r_st, 400.0) - 1) < 0.02
d_theta = (dark["best_params"]["theta"] - theta_dark_exact + np.pi) % (2 * np.pi) - np.pi
assert abs(d_theta) < 1e-3 and h4_photons(dark["best_params"]["theta"]) < thermal < h4_photons(bright["best_params"]["theta"])
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The exact selection rules of `symmetry_from_field`, checked by the symmetry-group engine, turn "which comb do I
#   want" into a search over colours and polarizations, including colours with a common factor.
# - `optimize_design` finds the squeezing for a target leak, activation or Stokes anisotropy, `sensitivity_scan` says how
#   tightly it must be held, and `pareto_front` exposes the brightness ceiling of fluctuation-induced effects.
# - With $\chi_\pm$ from three pairs of TDSE runs, the squeezing angle of a $2\omega$ mode can darken or brighten an even
#   harmonic of hydrogen at will.
# - The other design tools of the library, for sources and measurements: [chapter 7](../07_detection_inference_evidence/README.md).
#   Back to the start of this chapter: [9.1](01_dynamical_symmetry.ipynb).
