# %% [markdown]
# The bicircular field of notebook 9.2 forbids the harmonics $3n$ through its three-fold dynamical symmetry. If part of
# the driver is a quantum mode, its fluctuations break that symmetry shot by shot while keeping it on average, and the
# forbidden lines light up in the photon-counting spectrum with an intensity proportional to the **variance** of the
# fluctuations: a fluctuation-induced, mean-free breaking. The helicities of the allowed lines survive. This is the
# bicircular extension of the forbidden-geometry effect of notebook 9.10, proposed by Stammer, Granados and Rivera-Dean
# (arXiv:2603.24377, a **preprint**).
#
# This notebook has four parts: the selection-rule model of `chiral_qhhg`; the symmetry argument for which quantum
# modes can open the $3n$ lines; an ab initio check, in which the 3D TDSE of hydrogen provides the linear response of
# the forbidden lines to a quantum $2\omega$ mode; and the Stokes statistics of a two-polarization quantum driver.
#
# **You will learn**
# - the model comb `bicircular_quantum_lines`, exact classical rules at zero variance and a leak linear in it;
# - why amplitude noise of the two colours cannot open the $3n$ lines, while a mode of the other helicity can, and which
#   lines open for other colour ratios (none for $\omega$-$3\omega$);
# - how to get the leak coefficient, the helicity and the photon statistics of the activated lines from three TDSE runs;
# - the Stokes statistics of the Husimi ensemble, and how they differ from the variances of the Stokes operators.
#
# Library modules used: `ultrafastq.chiral_qhhg`, `ultrafastq.symmetry`, `ultrafastq.media`, `ultrafastq.tdse3d`,
# `ultrafastq.applications`, `ultrafastq.structured_light`, `ultrafastq.gaussian_multimode`, `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import time

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The experiment of §3 as a setup: the bicircular driver of notebook 9.2 (400 nm $\sigma^+$ and 200 nm $\sigma^-$,
# 0.03 a.u. per colour, which is $6.3 \times 10^{13}$ W/cm² each) with a quantum mode at $2\omega$, linearly
# polarized along $x$, in squeezed vacuum (rms fields of $3 \times 10^{-3}$ and $3 \times 10^{-4}$ a.u. in its two
# quadratures), on hydrogen in the 3D TDSE of `PolarizedAtom`; the run's 12 cycles are printed as set.

# %%
from ultrafastq.media import BicircularDriver
from ultrafastq.tdse3d.fedvr import graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom

viz.setup(BicircularDriver(0.03, 0.03, 0.114, quantum_frequency=2, quantum_polarization="linear_x", sigma_max=3e-3,
                           sigma_min=3e-4, envelope="flat", ramp_cycles=2.0),
          PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8,
                        r_abs=35.0, width=15.0, n_bound=3, l_bound=2),
          run=dict(n_cycles=12))

# %% [markdown]
# ## 1. The model comb
#
# `asymmetry_variance(n_bar, r)` is the relative variance $v = (\sinh^2 r + \tfrac12)/\bar n$ of the field-asymmetry
# parameter of a bright bicircular driver whose fluctuation mode is squeezed by $r$ (vacuum floor $1/2\bar n$).
# `bicircular_quantum_lines(q_max, ratio, asym_variance, leak_coeff)` places the allowed lines $3k \pm 1$ with their
# helicities (from `structured_light`), dresses them by $(1 + v)$ and leaks $\kappa v$ into the forbidden lines that the
# fluctuations open at first order, the $3n$ lines for $\omega$-$2\omega$ (section 2 says which they are for other
# ratios), $\kappa$ being the leak coefficient: at leading order the forbidden amplitude is proportional to the per-shot
# asymmetry, which has zero mean, so the forbidden intensity follows its variance. The library tags the model with its
# provenance.

# %%
from ultrafastq import provenance
from ultrafastq.chiral_qhhg import asymmetry_variance, bicircular_quantum_lines

entry = provenance.PREPRINTS["2603.24377"]
print(f"arXiv:2603.24377 '{entry['title']}' ({entry['authors']}, {entry['year']}): status {provenance.status_of('2603.24377')}")
v = asymmetry_variance(50.0, 1.2)
classical = bicircular_quantum_lines(15, 2, asym_variance=0.0)
quantum = bicircular_quantum_lines(15, 2, asym_variance=v, leak_coeff=1.0)
print(f"n_bar = 50, r = 1.2: v = {v:.5f} ((sinh^2 1.2 + 1/2)/50 = {(np.sinh(1.2) ** 2 + 0.5) / 50:.5f}); "
      f"provenance tag: {quantum['provenance']}")
print("classical intensities:", classical["intensity"].tolist())
print("helicities:          ", quantum["helicity"].tolist())

fig, ax = plt.subplots(figsize=(7.0, 3.4))
colours = {1: "tab:green", -1: "tab:red", 0: "grey"}
for q, I, h, forb in zip(quantum["orders"], quantum["intensity"], quantum["helicity"], quantum["forbidden_line"]):
    ax.bar(q, I, color=colours[int(h)], hatch="//" if forb else None, edgecolor="k", lw=0.4)
ax.set(yscale="log", xlabel="harmonic order", ylabel="intensity (plateau = 1)", xticks=range(1, 16),
       title=r"Model comb: $\sigma_+$ green, $\sigma_-$ red, hatched: leaked $3n$ lines ($\kappa = 1$)")
fig.tight_layout()

# %% [markdown]
# The classical field that the model comb starts from, as the `bicircular_rosette` view draws it with §3's values
# (0.03 a.u. per colour at 400 nm, the 12-cycle pulse): the trefoil and the orders its symmetry allows, $3n \pm 1$,
# with their helicities. The comb above leaks into the $3n$ lines that it forbids; no view draws the lines that the
# fluctuations open.

# %%
viz.mechanism(name="bicircular_rosette", E1=0.03, E2=0.03, omega=0.114, n_cycles=12, q_max=15)

# %% [markdown]
# ## 2. Which quantum modes can open the $3n$ lines?
#
# A fluctuating mode $(m_f, \boldsymbol\varepsilon_f)$ with complex amplitude $\beta$ enters the emission at first order as
# $\chi_+\beta + \chi_-\beta^*$. `symmetry.noisy_chirality.first_order_channel_dimension` finds the dipoles that this first
# order term can have at each harmonic, given the symmetry group of the mean field. Noise in the amplitude of either
# colour keeps its polarization, so the field in every shot is still a (rescaled, rotated) trefoil and the $3n$ lines stay
# dark at all orders; a mode with the other helicity at either frequency, or a linear one, opens them, in both
# helicities. `media.BicircularDriver` follows the same rule for its `quantum_polarization`.

# %%
from ultrafastq.symmetry import dynamical_symmetry_group
from ultrafastq.symmetry.noisy_chirality import first_order_channel_dimension

x, y, z = np.eye(3).astype(complex)
s_plus, s_minus = (x + 1j * y) / np.sqrt(2), (x - 1j * y) / np.sqrt(2)
group = dynamical_symmetry_group([(1, s_plus), (2, s_minus)], max_order=6, time_steps=12)
modes = {"amplitude of w (sigma+)": (1, s_plus), "amplitude of 2w (sigma-)": (2, s_minus),
         "2w, sigma+": (2, s_plus), "2w, linear along x": (2, x), "w, sigma-": (1, s_minus), "2w, along z": (2, z)}
opens = {}
for name, (m, e) in modes.items():
    dims = [first_order_channel_dimension(group, m, e, q) for q in range(1, 10)]
    opens[name] = [dims[q - 1] for q in (3, 6, 9)]
    print(f"{name:26s} first-order dimensions q = 1..9: {dims}  -> 3n lines {'open' if any(opens[name]) else 'protected'}")

# %% [markdown]
# **Other colour ratios.** The asymmetry fluctuations are photons of the polarization orthogonal to each colour,
# $(\sigma, m) = (-1, 1)$ and $(+1, r)$. Absorbed or emitted once, such a photon moves an allowed harmonic of the
# photon-number lattice of notebook 9.1 by $\pm(\sigma, m)$, which reaches the orders $q \equiv \pm 3 \pmod{r+1}$, with
# helicity $+1$ at $q \equiv 3$ and $-1$ at $q \equiv -3$. For $\omega$-$2\omega$ both are the $3n$ lines (both helicities).
# For $\omega$-$3\omega$ they fall on the allowed lines: both colours and their noise are odd harmonics, every shot keeps
# the inversion with a half-period shift, and no even order opens at any order in the noise (notebook 9.12). For
# $\omega$-$4\omega$ the opened lines are $5n \pm 2$, each with one helicity. `bicircular_quantum_lines` follows this rule
# for every ratio, and the first-order analysis above, run on the group of each pair, agrees.

# %%
ratio_lines = {r: bicircular_quantum_lines(12, r, asym_variance=0.1) for r in (2, 3, 4)}
ratio_agree = {}
for r, (steps, lines_r) in zip((2, 3, 4), ((12, ratio_lines[2]), (12, ratio_lines[3]), (10, ratio_lines[4]))):
    leak = lines_r["orders"][lines_r["forbidden_line"]]
    hel = lines_r["helicity"][lines_r["forbidden_line"]]
    dark = lines_r["orders"][lines_r["intensity"] == 0]
    grp = dynamical_symmetry_group([(1, s_plus), (r, s_minus)], max_order=6, time_steps=steps)
    lit = [q for q in range(1, 13) if max(first_order_channel_dimension(grp, m, e, q) for m, e in ((1, s_minus), (r, s_plus))) > 0]
    ratio_agree[r] = sorted(set(range(1, 13)) - set(dark.tolist())) == lit
    print(f"w-{r}w: leaked lines {leak.tolist()} with helicities {hel.tolist()}; dark orders {dark.tolist()}; "
          f"first-order rule of the group agrees: {ratio_agree[r]}")

# %% [markdown]
# ## 3. The leak computed ab initio: hydrogen in the 3D TDSE
#
# Take the bicircular driver of notebook 9.2 (400 nm and 200 nm, 0.03 a.u. each, 12 cycles) and add a quantum mode at
# $2\omega$, linearly polarized along $x$, in a squeezed vacuum: `BicircularDriver(..., quantum_frequency=2,
# quantum_polarization="linear_x", sigma_max, sigma_min)`, with rms fields $\sigma_{\max}$ and $\sigma_{\min}$ of its
# anti-squeezed and squeezed quadratures (Husimi widths). A shot with mode amplitude $\delta = q + ip$ adds
# $\mathrm{Re}[\delta e^{-2i\omega t}]\hat x$ to the field. For small fluctuations the spectral amplitude of a harmonic is
# linear in $(q, p)$, $J = J_0 + qA + pB$, so three deterministic runs ($\delta = 0$, $\epsilon$, $i\epsilon$) give the
# floor $J_0$ and the responses $A$, $B$; a fourth run at $2\epsilon$ checks the linearity. The Husimi average of the
# quadratic yield is then exact: `applications.forbidden_harmonics.gaussian_yield_moments` returns its mean, the
# activated part $\sigma_{\max}^2\sum|A|^2 + \sigma_{\min}^2\sum|B|^2$ and the photon statistics ($g^{(2)}$ of the
# activated part).
#
# `PolarizedAtom.run` accepts any object with the pulse's time grid and a `field_vector(t)`; the small adapter below
# hands it the driver's field for a fixed amplitude of the quantum mode.

# %%
from ultrafastq.media import BicircularDriver
from ultrafastq.tdse3d.fedvr import graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom


class DriverPulse:
    """The field of a BicircularDriver, with its quantum mode at a fixed complex amplitude delta, for PolarizedAtom."""

    def __init__(self, driver, n_cycles, delta=0.0):
        self.driver, self.n_cycles, self.delta = driver, n_cycles, delta
        self.omega = driver.omega
        self.tau = 2 * np.pi * n_cycles / driver.omega

    def field_vector(self, t):
        E = self.driver.field(np.atleast_1d(np.asarray(t, float)), self.n_cycles, delta=self.delta)
        return np.column_stack([E, np.zeros(len(E))])


omega, E0, n_cycles = 0.114, 0.03, 12
sigma_max, sigma_min = 3e-3, 3e-4                    # rms fields (a.u.) of the quadratures: 10 % and 1 % of E0
driver = BicircularDriver(E0, E0, omega, quantum_frequency=2, quantum_polarization="linear_x",
                          sigma_max=sigma_max, sigma_min=sigma_min, envelope="flat", ramp_cycles=2.0)
atom = PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8,
                     r_abs=35.0, width=15.0, n_bound=3, l_bound=2)
eps = 1e-5                                           # finite-difference amplitude (a.u.), 0.03 % of E0
runs = {}
t0 = time.perf_counter()
for name, delta in (("floor", 0.0), ("q", eps), ("p", 1j * eps), ("2q", 2 * eps)):
    runs[name] = atom.run(DriverPulse(driver, n_cycles, delta), dt=0.05, pts_per_cycle=60)
print(f"four TDSE runs of hydrogen: {time.perf_counter() - t0:.0f} s")

# %% [markdown]
# The spectral amplitude of $a_x + i a_y$ (window and convention of `media.helicity_spectrum`) is taken in a window of
# $\pm 0.3$ orders around $+q\omega$ ($\sigma_+$) and $-q\omega$ ($\sigma_-$).

# %%
from ultrafastq.applications.forbidden_harmonics import gaussian_yield_moments

t = runs["floor"]["t"]
F = np.fft.fftfreq(t.size, t[1] - t[0]) * 2 * np.pi / omega
window = np.hanning(t.size)
J = {k: np.fft.fft((r["acceleration"][:, 0] + 1j * r["acceleration"][:, 1]) * window) * (t[1] - t[0])
     for k, r in runs.items()}
A, B = (J["q"] - J["floor"]) / eps, (J["p"] - J["floor"]) / eps
lines = {}
for q in range(1, 10):
    both = np.abs(np.abs(F) - q) < 0.3
    plus, minus = np.abs(F - q) < 0.3, np.abs(F + q) < 0.3
    lin = np.linalg.norm((J["2q"] - J["floor"])[both] - 2 * (J["q"] - J["floor"])[both]) / np.linalg.norm(
        2 * (J["q"] - J["floor"])[both])
    mom = gaussian_yield_moments(J["floor"][both], A[both], B[both], sigma_max, sigma_min, n_samples=40_000,
                                 rng=np.random.default_rng(q))
    act_plus = sigma_max**2 * np.sum(np.abs(A[plus]) ** 2) + sigma_min**2 * np.sum(np.abs(B[plus]) ** 2)
    act_minus = sigma_max**2 * np.sum(np.abs(A[minus]) ** 2) + sigma_min**2 * np.sum(np.abs(B[minus]) ** 2)
    lines[q] = dict(floor=mom["floor_yield"], mean=mom["mean_yield"], activated=mom["mean_activated"],
                    g2=mom["g2_activated"], valid=mom["one_quadrature_limit_valid"], mc=mom["mc"], linearity=lin,
                    helicity=(act_plus - act_minus) / (act_plus + act_minus),
                    slope=(np.sum(np.abs(A[both]) ** 2), np.sum(np.abs(B[both]) ** 2)))
print(f"{'q':>2s} {'floor':>10s} {'with the mode':>14s} {'activated':>10s} {'helicity':>9s} {'g2 act.':>8s} {'nonlinearity':>13s}")
for q, L in lines.items():
    g2 = f"{L['g2']:8.3f}" if q % 3 == 0 else f"{'-':>8s}"      # for allowed lines the activated part is a small correction
    print(f"{q:2d} {L['floor']:10.3e} {L['mean']:14.3e} {L['activated']:10.3e} {L['helicity']:+9.2f} "
          f"{g2} {L['linearity']:13.1e}")
change = {q: L["mean"] / L["floor"] - 1 for q, L in lines.items()}
print("yield with the mode over the floor: "
      + ", ".join(f"H{q} {100 * c:+.1f} %" if q % 3 else f"H{q} x{1 + c:.0f}" for q, c in change.items()))

# %% [markdown]
# Without the quantum mode the $3n$ lines carry only the floor that the envelope leaves (notebook 9.2). With it, they
# grow by an order of magnitude or more. The allowed lines change much less, and the more the higher the line: H1, H2
# and H4 by a few per cent at most, H5 and H7 by about a fifth, and H8, whose floor is the weakest of the allowed lines,
# nearly doubles (the part of the linear mode that co-rotates with the $2\omega$ colour rescales the trefoil, which moves
# the steep high lines most); the activated $3n$ lines have both helicities, as
# section 2 predicts, and the super-Poissonian statistics of a single squeezed quadrature ($g^{(2)} \approx 3$). The
# response is linear to within a few per mille at $\epsilon$ (the column "nonlinearity" compares the run at $2\epsilon$).
#
# The **leak coefficient** of the model follows: the activated $3n$ yield relative to the neighbouring allowed line, per
# unit relative variance $v = (\sigma_{\max}^2 + \sigma_{\min}^2)/E_0^2$ of the quantum mode. Because the activated yield
# is exactly quadratic in the widths, the comb for any squeezing follows from the same three runs.

# %%
v_mode = (sigma_max**2 + sigma_min**2) / E0**2
kappa = {q: lines[q]["activated"] / max(lines[q - 1]["floor"], lines[q + 1]["floor"]) / v_mode for q in (3, 6)}
print(f"relative variance of the mode v = {v_mode:.4f}; leak coefficients: "
      + ", ".join(f"H{q}: kappa = {k:.3f}" for q, k in kappa.items()))

fig, ax = plt.subplots(figsize=(7.0, 3.6))
qs = np.arange(1, 10)
for scale, mk in ((0.0, "s"), (1.0, "o"), (2.0, "^")):
    yields = [lines[q]["floor"] + scale**2 * (sigma_max**2 * lines[q]["slope"][0] + sigma_min**2 * lines[q]["slope"][1])
              for q in qs]
    ax.semilogy(qs + 0.12 * (scale - 1), yields, mk, label="no quantum mode" if scale == 0 else
                f"$\\sigma_{{\\max}}$ = {scale * sigma_max:.0e} a.u.")
for q in (3, 6, 9):
    ax.axvline(q, color="grey", ls=":", lw=0.8)
ax.set(xlabel="harmonic order", ylabel="mean yield (arb. u.)", xticks=qs,
       title="Hydrogen, bicircular driver with a squeezed $2\\omega$ mode")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Stokes statistics of a two-polarization quantum driver
#
# `chiral_qhhg.stokes_statistics` returns the Stokes parameters $S_0 = I_+ + I_-$, $S_1 = 2\mathrm{Re}(E_+^*E_-)$,
# $S_2 = 2\mathrm{Im}(E_+^*E_-)$, $S_3 = I_+ - I_-$ averaged over the Husimi ensemble of a $\sigma_+$ coherent driver with
# the $\sigma_-$ mode squeezed: the statistics of the classical fields that the ensemble model uses as shots. With
# per-axis Husimi variances $s_x^2 = (e^{-2r}+1)/4$ and $s_y^2 = (e^{2r}+1)/4$ of the squeezed mode they are, exactly,
# $\mathrm{Var}\,S_1 = 4\bar n s_x^2 + 2(s_x^2 + s_y^2)$ and $\mathrm{Var}\,S_2 = 4\bar n s_y^2 + 2(s_x^2 + s_y^2)$, so
# their ratio tends to $e^{-2r}$ for a bright driver; swapping $\sigma_+$ and $\sigma_-$ flips $\langle S_3\rangle$ (the
# mirror image).
#
# A polarimeter measures the Stokes **operators** instead. `structured_light.stokes_covariance` gives their variances
# for the same two-mode Gaussian state (its $S_1, S_2, S_3$ are, in the $(\sigma_+, \sigma_-)$ basis, the $S_3, S_1, S_2$
# above): $\mathrm{Var}\,\hat S_1 = \bar n e^{-2r} + \sinh^2 r$, ratio $e^{-4r}$. The Husimi ensemble adds the vacuum
# noise of its anti-normal ordering, $\mathrm{Var}_Q S_k = \mathrm{Var}\,\hat S_k + \langle\hat S_0\rangle + 2$ for the
# two transverse components.

# %%
from ultrafastq.chiral_qhhg import stokes_statistics
from ultrafastq.gaussian_multimode import MultimodeGaussianState, squeezer_symplectic
from ultrafastq.structured_light import stokes_covariance

n_bar = 100.0
stokes_rows = {}
for r in (0.0, 0.4, 0.8):
    st = stokes_statistics(np.sqrt(n_bar), r_minus=r, n_samples=400_000, rng=np.random.default_rng(6))
    sx2, sy2 = (np.exp(-2 * r) + 1) / 4, (np.exp(2 * r) + 1) / 4
    exact = (4 * n_bar * sx2 + 2 * (sx2 + sy2), 4 * n_bar * sy2 + 2 * (sx2 + sy2))
    gauss = MultimodeGaussianState.vacuum(2).apply_symplectic(squeezer_symplectic([0.0, r])).displace([np.sqrt(n_bar), 0.0])
    op = stokes_covariance(gauss)
    stokes_rows[r] = (st, exact, op)
    print(f"r = {r}: <S3>/<S0> = {st['degree_circular']:.4f}; Husimi Var S1 = {st['var_S1']:.1f} (exact {exact[0]:.1f}), "
          f"Var S2 = {st['var_S2']:.1f} (exact {exact[1]:.1f}), ratio {st['var_S1'] / st['var_S2']:.4f} (e^-2r = {np.exp(-2 * r):.4f})")
    print(f"        operators: Var S1 = {op['S2_var']:.2f}, Var S2 = {op['S3_var']:.2f}, ratio {op['S2_var'] / op['S3_var']:.4f} "
          f"(e^-4r = {np.exp(-4 * r):.4f}); Husimi minus operator variance {exact[0] - op['S2_var']:.2f} "
          f"(<S0> + 2 = {op['S0_mean'] + 2:.2f})")
mirror = stokes_statistics(0.0, alpha_minus=np.sqrt(n_bar), n_samples=400_000, rng=np.random.default_rng(6))
print(f"mirror image (sigma- driver): <S3>/<S0> = {mirror['degree_circular']:.4f}")

# %% [markdown]
# ## Checks
#
# The model comb reproduces the classical rules at $v = 0$ and leaks exactly $\kappa v$; the first-order symmetry analysis
# protects the $3n$ lines against amplitude noise and opens them for the other helicity; for other ratios the comb leaks
# into $3n$ ($r = 2$), nothing ($r = 3$, every even order dark) and $5n \pm 2$ ($r = 4$), as the group analysis says; in the TDSE the response is
# linear (below 2 %), the activated $3n$ lines exceed their floor three times or more and are not single-helicity, their
# $g^{(2)}$ is close to 3, the moments agree with a Monte Carlo of the same quadratic model, and every allowed line
# changes at least ten times less than H3 (H1, H2 and H4 by less than 5 %, H5 and H7 by less than 25 %, H8 by less
# than a factor two); the Stokes statistics agree with their closed
# forms within 2 %, the operator variances with theirs to round-off, and the two differ by $\langle\hat S_0\rangle + 2$.

# %%
assert np.array_equal(classical["intensity"], np.array([0.0 if q % 3 == 0 else 1.0 for q in range(1, 16)]))
assert np.allclose(quantum["intensity"][2::3], v) and np.allclose(np.delete(quantum["intensity"], np.s_[2::3]), 1 + v)
assert list(quantum["helicity"][:6]) == [1, -1, 0, 1, -1, 0]
assert abs(v - (np.sinh(1.2) ** 2 + 0.5) / 50) < 1e-15
assert opens["amplitude of w (sigma+)"] == [0, 0, 0] and opens["amplitude of 2w (sigma-)"] == [0, 0, 0]
assert all(d == 2 for d in opens["2w, sigma+"] + opens["2w, linear along x"] + opens["w, sigma-"])
assert ratio_lines[2]["orders"][ratio_lines[2]["forbidden_line"]].tolist() == [3, 6, 9, 12]
assert not ratio_lines[3]["forbidden_line"].any() and np.all(ratio_lines[3]["intensity"][1::2] == 0)
assert ratio_lines[4]["orders"][ratio_lines[4]["forbidden_line"]].tolist() == [2, 3, 7, 8, 12]
assert ratio_lines[4]["helicity"][ratio_lines[4]["forbidden_line"]].tolist() == [-1, 1, -1, 1, -1]
assert all(ratio_agree.values())
for q in (3, 6, 9):
    L = lines[q]
    assert L["linearity"] < 0.02 and L["activated"] > 3 * L["floor"] and abs(L["helicity"]) < 0.9
    assert L["valid"] and abs(L["g2"] - 3) < 0.1
    assert abs(L["mc"]["mean_yield"] / L["mean"] - 1) < 0.03
assert max(abs(change[q]) for q in (1, 2, 4)) < 0.05 and max(abs(change[q]) for q in (5, 7)) < 0.25 and abs(change[8]) < 1.0
assert all(abs(change[q]) < 0.1 * change[3] for q in (1, 2, 4, 5, 7, 8))
for r, (st, exact, op) in stokes_rows.items():
    assert abs(st["var_S1"] / exact[0] - 1) < 0.02 and abs(st["var_S2"] / exact[1] - 1) < 0.02
    assert np.isclose(op["S2_var"], n_bar * np.exp(-2 * r) + np.sinh(r) ** 2) and np.isclose(op["S3_var"], n_bar * np.exp(2 * r) + np.sinh(r) ** 2)
    assert np.isclose(exact[0] - op["S2_var"], op["S0_mean"] + 2)
assert abs(stokes_rows[0.0][0]["degree_circular"] - n_bar / (n_bar + 2)) < 2e-3
assert abs(mirror["degree_circular"] + stokes_rows[0.0][0]["degree_circular"]) < 2e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `bicircular_quantum_lines` is a selection-rule model (preprint arXiv:2603.24377): exact classical rules at zero
#   variance, a $3n$ leak linear in the variance of the fluctuations, allowed helicities preserved.
# - Only a mode with a different polarization from the colour it accompanies can open the $3n$ lines; amplitude noise
#   cannot (`symmetry.noisy_chirality`). For a ratio $r$ the opened lines are $q \equiv \pm 3 \pmod{r+1}$: none for
#   $\omega$-$3\omega$, whose odd-harmonic noise keeps every even order dark.
# - Three runs of the 3D TDSE give the ab initio leak: for hydrogen the $3n$ lines activated by a squeezed linear $2\omega$
#   mode rise by an order of magnitude above the envelope floor, in both helicities, with $g^{(2)} \approx 3$.
# - The Husimi-ensemble Stokes statistics are the statistics of the model's shots; the operator variances, which a
#   polarimeter measures, are smaller by $\langle\hat S_0\rangle + 2$.
# - Next: quantum noise and the inversion symmetry of a linearly driven atom ([9.12](12_noise_and_inversion_symmetry.ipynb)).
#   Forbidden harmonics of crystals under quantum light are in [chapter 4](../04_solids_and_quantum_materials/README.md).
