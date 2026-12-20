# %% [markdown]
# An atom in a linearly polarized, monochromatic field emits only odd harmonics: the field changes sign every half
# cycle, and the atom has inversion symmetry (notebook 9.1). A weak second colour at $2\omega$ breaks that symmetry. When
# the second colour is a **quantum mode**, the even harmonics it opens carry its quantum statistics, and they appear
# even when the mode is in its vacuum state. `ultrafastq.qhhg.noise_symmetry_breaking` gives the algebra. To first order
# in the mode's field $E_0\,\mathrm{Re}[e\,e^{-2i\omega t}]$, the amplitude of an even harmonic is
#
# $$A = \chi_+\,e + \chi_-\,e^* ,$$
#
# where $\chi_+$ absorbs a photon of the mode and $\chi_-$ emits one. Two classical runs with the mode in the cosine and
# sine quadratures give $\chi_\pm = (B_{\cos} \mp iB_{\sin})/2$ (`chi_from_quadratures`). Quantized ($e \to a$, in units
# of the mode's single-photon field), the photons in the even harmonic are
#
# $$\langle A^\dagger A\rangle = |\chi_+|^2 n + |\chi_-|^2 (n + 1) + 2\,\mathrm{Re}\left(\chi_+^*\chi_-\langle a^\dagger a^\dagger\rangle\right)$$
#
# (`forbidden_photons`): the $|\chi_-|^2$ term is seeded by vacuum, and the last term lets squeezed vacuum steer the
# yield with its squeezing angle.
#
# This notebook computes $\chi_\pm$ for hydrogen from the 3D TDSE, evaluates the even harmonics for vacuum, coherent,
# thermal and squeezed modes by two routes, and then asks the symmetry question in general: which noise can open which
# channel, here for the chiral-only channels of notebook 9.4.
#
# **You will learn**
# - how to extract $\chi_\pm$ from two pairs of deterministic TDSE runs, minding the sign convention of the Fourier
#   transform;
# - the vacuum-seeded even harmonic that a semiclassical average misses, and the squeezing-angle steering;
# - the Wigner route, exact for linear response, as an independent check;
# - why noise confined to odd harmonics can never open even orders, ab initio and with `symmetry.noisy_chirality`.
#
# Library modules used: `ultrafastq.qhhg.noise_symmetry_breaking`, `ultrafastq.tdse3d`, `ultrafastq.numerics.spectra`,
# `ultrafastq.symmetry`, `ultrafastq.viz`.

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
# ## 1. The response of hydrogen to a weak second colour
#
# `tdse3d.TDSE3D` solves the 3D TDSE with the field along $z$ ($m = 0$, partial waves up to $l = 16$ on a 60-bohr grid);
# `tdse3d.pulses.TwoColourPulse` gives $E_0 f(t)[\cos\omega t + \epsilon\cos(2\omega t + \phi)]$ with one-cycle ramps
# (the settings of the validation record `tdse3d_kernels_and_fields`, 400 nm, 0.05 a.u., six cycles). The part of the dipole
# acceleration odd in $\epsilon$, $[a(\epsilon) - a(-\epsilon)]/2\epsilon$, is the first-order response; with
# $\phi = 0$ it gives $B_{\cos}$ and with $\phi = -\pi/2$ (the field $\epsilon\sin 2\omega t$, i.e. $e = i\epsilon$) $B_{\sin}$.
#
# **Sign convention.** The amplitude for emitting a photon of frequency $\Omega$ is $\int a(t)\,e^{+i\Omega t}dt$, the
# complex conjugate of the discrete Fourier transform of numpy (and of `numerics.spectra.spectrum_from_acceleration`),
# which uses $e^{-i\Omega t}$. With the other sign the roles of $\chi_+$ and $\chi_-$ swap, so the cell conjugates. The
# library's ready-made H2+ response (`h2plus_even_harmonic_response`, end of section 2) uses the same emission sign
# (`conventions.emission_sign`).

# %%
from ultrafastq.numerics.spectra import spectrum_from_acceleration
from ultrafastq.tdse3d.pulses import TwoColourPulse
from ultrafastq.tdse3d.solver import TDSE3D

omega, E0, n_cycles, eps = 0.114, 0.05, 6, 0.01
solver = TDSE3D(l_max=16, dr=0.2, r_abs=40.0, width=20.0, n_bound=3, l_bound=2)
orders = np.arange(1, 12)


def emission(run):
    """Emission amplitudes int a(t) exp(+i q omega t) dt at the harmonic orders (conjugate of numpy's transform)."""
    sp = spectrum_from_acceleration(run["t"], run["acceleration"], omega)
    idx = [int(np.argmin(np.abs(np.asarray(sp["harmonics"]) - q))) for q in orders]
    return np.conj(np.asarray(sp["amplitude"])[idx])


t0 = time.perf_counter()
amp = {}
for e, phi in ((0.0, 0.0), (eps, 0.0), (-eps, 0.0), (eps, -np.pi / 2), (-eps, -np.pi / 2), (2 * eps, 0.0), (-2 * eps, 0.0)):
    amp[(e, phi)] = emission(solver.run(TwoColourPulse(E0, omega, n_cycles, eps=e, phi=phi, ramp_cycles=1.0),
                                        dt=0.05, pts_per_cycle=60, omega=omega))
print(f"seven TDSE runs: {time.perf_counter() - t0:.0f} s")
B0 = amp[(0.0, 0.0)]
B_cos = (amp[(eps, 0.0)] - amp[(-eps, 0.0)]) / (2 * eps)
B_sin = (amp[(eps, -np.pi / 2)] - amp[(-eps, -np.pi / 2)]) / (2 * eps)
B_cos2 = (amp[(2 * eps, 0.0)] - amp[(-2 * eps, 0.0)]) / (4 * eps)

# %% [markdown]
# The experiment of this notebook as a setup: the linear $\omega$ pulse of the runs above (400 nm, 0.05 a.u., which
# is $8.8 \times 10^{13}$ W/cm², six cycles with one-cycle ramps: the floor run's pulse, with $\epsilon = 0$) and a
# weak quantum mode at $2\omega$, here §2's squeezed vacuum of one photon ($r = \operatorname{arsinh} 1$), on
# hydrogen in the 3D TDSE of `TDSE3D` (partial waves up to $l = 16$ on a 0.2-bohr grid). The classical runs give the
# response $\chi_\pm$ to that mode, and §2 quantizes it.

# %%
viz.setup((TwoColourPulse(E0, omega, n_cycles, eps=0.0, ramp_cycles=1.0),
           viz.sources.state(cov=np.diag([np.exp(-2 * np.arcsinh(1.0)), np.exp(2 * np.arcsinh(1.0))]) / 2,
                             mean=[0.0, 0.0], label="2ω mode: squeezed vacuum, n = 1")),
          solver)

# %% [markdown]
# The even orders respond strongly to the second colour, the odd ones hardly at all at first order; doubling $\epsilon$
# leaves the first-order response unchanged within a per cent (linearity). Then $\chi_\pm$: at these low orders the atom
# is in the multiphoton regime (Keldysh parameter about 2), and absorbing the $2\omega$ photon, which needs fewer driver
# photons than emitting one, dominates; H2 even contains the elastic scattering of the $2\omega$ photon itself.

# %%
from ultrafastq.qhhg.noise_symmetry_breaking import chi_from_quadratures

chi_p, chi_m = chi_from_quadratures(B_cos, B_sin)
even = orders % 2 == 0
print(f"{'q':>2s} {'|B0|^2':>10s} {'|B_cos|^2':>10s} {'|B_sin|^2':>10s} {'|chi+|':>8s} {'|chi-|':>8s} {'linearity':>10s}")
for k, q in enumerate(orders):
    lin = abs(B_cos2[k] - B_cos[k]) / abs(B_cos[k])
    print(f"{q:2d} {abs(B0[k]) ** 2:10.3e} {abs(B_cos[k]) ** 2:10.3e} {abs(B_sin[k]) ** 2:10.3e} "
          f"{abs(chi_p[k]):8.4f} {abs(chi_m[k]):8.4f} {lin:10.1e}")

# %% [markdown]
# The rule that the second colour breaks, as the `selection_rules` view draws it for the linear $\omega$ alone: the
# odd orders, linearly polarized, and every even order forbidden, the orders whose response the table lists.

# %%
viz.mechanism(name="selection_rules", components=((1, 0),), n_max=11)

# %% [markdown]
# ## 2. Even harmonics from a quantum mode
#
# `mode_moments(kind, ...)` gives $\langle a\rangle$, $n = \langle a^\dagger a\rangle$ and $m = \langle a^2\rangle$ for a
# coherent, thermal, squeezed-vacuum or vacuum mode, and `forbidden_photons` the even-harmonic photons, in units of the
# square of the mode's single-photon field relative to $E_0$. Below they are divided by the photons of the odd
# neighbour (H3 for H2 and H4, H5 for H6), for modes with about one photon. `semiclassical_route` is the same average
# with the mode treated as a classical random field: it lacks the vacuum term.

# %%
from ultrafastq.qhhg.noise_symmetry_breaking import forbidden_photons, mode_moments, semiclassical_route

r1 = np.arcsinh(1.0)                                   # squeezed vacuum with n = sinh^2 r = 1
states = {"vacuum": mode_moments("vacuum"), "coherent, alpha = 1": mode_moments("coherent", alpha=1.0),
          "thermal, n = 1": mode_moments("thermal", n=1.0),
          "squeezed vacuum, n = 1, theta = 0": mode_moments("squeezed_vacuum", r=r1, theta=0.0),
          "squeezed vacuum, n = 1, theta = pi": mode_moments("squeezed_vacuum", r=r1, theta=np.pi)}
neighbour = {2: 3, 4: 3, 6: 5}
table = {}
for name, mom in states.items():
    row = {q: float(forbidden_photons(chi_p[q - 1], chi_m[q - 1], mom)) / abs(B0[neighbour[q] - 1]) ** 2 for q in (2, 4, 6)}
    semi = {q: float(semiclassical_route(chi_p[q - 1], chi_m[q - 1], mom)) / abs(B0[neighbour[q] - 1]) ** 2 for q in (2, 4, 6)}
    table[name] = (row, semi)
    print(f"{name:34s} " + "  ".join(f"H{q}: {row[q]:9.3e} (semiclassical {semi[q]:9.3e})" for q in (2, 4, 6)))

# %% [markdown]
# **Squeezing-angle steering.** For squeezed vacuum the cross term turns with the squeezing angle $\theta$, so the even
# harmonic swings between $|\chi_+|^2 n + |\chi_-|^2(n+1) \mp 2\sinh r\cosh r\,|\chi_+\chi_-|$, about
# $n(|\chi_+| \mp |\chi_-|)^2$ for strong squeezing, around the thermal value $n(|\chi_+|^2 + |\chi_-|^2) + |\chi_-|^2$ of the
# same photon number.

# %%
thetas = np.linspace(0, 2 * np.pi, 181)
r_big = 1.5
fig, ax = plt.subplots(figsize=(6.4, 3.6))
steer = {}
for q in (2, 4, 6):
    cp, cm = chi_p[q - 1], chi_m[q - 1]
    th_val = float(forbidden_photons(cp, cm, mode_moments("thermal", n=np.sinh(r_big) ** 2)))
    y = np.array([float(forbidden_photons(cp, cm, mode_moments("squeezed_vacuum", r=r_big, theta=th))) for th in thetas])
    steer[q] = (y.min(), y.max(), th_val)
    ax.plot(thetas / np.pi, y / th_val, label=f"H{q}")
ax.axhline(1, color="k", ls=":", lw=1, label="thermal, same n")
ax.set(xlabel=r"squeezing angle $\theta$ ($\pi$)", ylabel="even-harmonic photons / thermal",
       title=f"Squeezed vacuum, r = {r_big}: the angle steers the even harmonics")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# **The same algebra for a molecule, from the library's stored runs.** `h2plus_even_harmonic_response(orders)` returns
# $B_0$, $B_{\cos}$, $B_{\sin}$ and $\chi_\pm$ of aligned H$_2^+$ (internuclear distance 2 bohr, 780 nm,
# $2\times10^{14}$ W/cm$^2$, a weak $2\omega$ mode in each quadrature), from single half-cycle bursts of the 3D TDSE stored
# with the library (the molecule itself is the subject of [chapter 10](../10_atoms_and_molecules/README.md)). Its spectra
# are emission amplitudes with the sign of section 1. The other sign would exchange $\chi_+$ and $\chi_-$: the thermal
# value $(|\chi_+|^2 + |\chi_-|^2)/|B_0|^2$ (even-harmonic photons per photon of the burst, per unit relative intensity of
# the mode) and the range over the squeezing angle would not change, the vacuum-seeded term $|\chi_-|^2$ would. In the
# plateau of H$_2^+$ the two channels are comparable, unlike the multiphoton orders of hydrogen above.

# %%
from ultrafastq.qhhg.noise_symmetry_breaking import h2plus_even_harmonic_response

mol = h2plus_even_harmonic_response(orders=[20, 30])
mol_B0 = np.abs(mol["B0"]) ** 2
mol_thermal = (np.abs(mol["chi_plus"]) ** 2 + np.abs(mol["chi_minus"]) ** 2) / mol_B0
mol_vacuum = np.abs(mol["chi_minus"]) ** 2 / mol_B0
mol_low = (np.abs(mol["chi_plus"]) - np.abs(mol["chi_minus"])) ** 2 / (np.abs(mol["chi_plus"]) ** 2 + np.abs(mol["chi_minus"]) ** 2)
for k, q in enumerate(mol["orders"]):
    print(f"H2+ H{q}: |chi+|/|B0| = {np.abs(mol['chi_plus'][k]) / np.sqrt(mol_B0[k]):.3f}, "
          f"|chi-|/|B0| = {np.abs(mol['chi_minus'][k]) / np.sqrt(mol_B0[k]):.3f}; thermal {mol_thermal[k]:.2f}, "
          f"vacuum-seeded {mol_vacuum[k]:.2f}; strong squeezing reaches down to {100 * mol_low[k]:.1f} % of thermal")

# %% [markdown]
# ## 3. A second route: Wigner samples
#
# For linear response the operator result can also be computed from Wigner samples $b$ of the mode, as the average of
# $|\chi_+ b + \chi_- b^*|^2$ minus the ordering correction $(|\chi_+|^2 - |\chi_-|^2)/2$ (`wigner_route`). Note that the
# correction is not the $-(|\chi_+|^2 + |\chi_-|^2)/2$ of the mode's own normal order: what is normally ordered is the
# harmonic. The samples below are drawn with the Wigner widths of each state.

# %%
from ultrafastq.qhhg.noise_symmetry_breaking import wigner_route

rng = np.random.default_rng(1)
N = 1_600_000


def wigner_samples(kind, **p):
    g = rng.standard_normal((2, N))
    if kind == "coherent":
        return p["alpha"] + 0.5 * (g[0] + 1j * g[1])
    if kind == "thermal":
        return np.sqrt((p["n"] + 0.5) / 2) * (g[0] + 1j * g[1])
    if kind == "squeezed_vacuum":
        return 0.5 * (np.exp(-p["r"]) * g[0] + 1j * np.exp(p["r"]) * g[1]) * np.exp(1j * p.get("theta", 0.0) / 2)
    return 0.5 * (g[0] + 1j * g[1])


q = 4
cp, cm = chi_p[q - 1], chi_m[q - 1]
routes = {}
for kind, p in (("vacuum", {}), ("coherent", {"alpha": 1.0}), ("thermal", {"n": 1.0}),
                ("squeezed_vacuum", {"r": r1, "theta": 0.0}), ("squeezed_vacuum", {"r": r1, "theta": 2.0})):
    exact = float(forbidden_photons(cp, cm, mode_moments(kind, **p)))
    routes[(kind, p.get("theta"))] = (wigner_route(cp, cm, wigner_samples(kind, **p)), exact)
    label = kind + "".join(f", {k} = {v:.3f}" for k, v in p.items())
    print(f"H{q}, {label:44s}: Wigner route {routes[(kind, p.get('theta'))][0]:.4f}, operator {exact:.4f}")

# %% [markdown]
# ## 4. Odd-harmonic noise cannot open even orders
#
# A field made only of odd harmonics of $\omega$, whatever their polarization, keeps the inversion combined with a
# half-period shift: $-\boldsymbol\varepsilon_m e^{im\pi} = \boldsymbol\varepsilon_m$ for odd $m$. Noise at $\omega$ or
# $3\omega$, in any quantum state, therefore leaves every shot odd-only. The TDSE confirms it: a weak $3\omega$ colour
# (a small pulse class with the same envelope) gives an even-order first-order response two to four orders of magnitude
# below that of a $2\omega$ colour of the same strength; what remains comes from the envelope, which breaks the
# half-cycle symmetry of any finite pulse.

# %%
class ThirdHarmonicPulse:
    """E0 f(t)[cos(omega t) + eps cos(3 omega t)] with the envelope of TwoColourPulse (length gauge: field only)."""

    def __init__(self, E0, omega, n_cycles, eps):
        self.E0, self.omega, self.n_cycles, self.eps = E0, omega, n_cycles, eps
        self.shape = TwoColourPulse(E0, omega, n_cycles, ramp_cycles=1.0)
        self.tau = self.shape.tau

    def field(self, t):
        t = np.asarray(t, float)
        return self.E0 * self.shape.envelope(t) * (np.cos(self.omega * t) + self.eps * np.cos(3 * self.omega * t))


B3 = (emission(solver.run(ThirdHarmonicPulse(E0, omega, n_cycles, eps), dt=0.05, pts_per_cycle=60, omega=omega))
      - emission(solver.run(ThirdHarmonicPulse(E0, omega, n_cycles, -eps), dt=0.05, pts_per_cycle=60, omega=omega))) / (2 * eps)
ratio_3w = {q: abs(B3[q - 1]) ** 2 / abs(B_cos[q - 1]) ** 2 for q in (2, 4, 6)}
print("even-order first-order response, 3w colour over 2w colour: "
      + ", ".join(f"H{q} {v:.1e}" for q, v in ratio_3w.items()))
print("odd orders respond to the 3w colour instead: " + ", ".join(f"H{q} |B|^2 = {abs(B3[q - 1]) ** 2:.2e}" for q in (3, 5)))

# %% [markdown]
# The rule for $\omega$ with a weak $3\omega$, linear and parallel, as the view draws it: still only the odd orders,
# since both colours are odd harmonics and every shot keeps the inversion with a half-period shift; the even-order
# response of the $3\omega$ colour above is the envelope's.

# %%
viz.mechanism(name="selection_rules", components=((1, 0), (3, 0)), n_max=11)

# %% [markdown]
# `symmetry.noisy_chirality` asks the same question for any mean field and any fluctuating mode, at first order and,
# for odd-harmonic noise, at all orders. Take $\omega$ circular plus $3\omega$ along $z$: its even orders are dark for
# achiral media and open for chiral ones (notebook 9.4). `noisy_chiral_channels(mean, noise)` returns, per order, the
# mean field's dimensions and the achiral first-order dimension in the fluctuating modes, and lists the chiral-only
# channels that stay **protected** or are **opened** (to achiral media, as a background to the chiral signal).

# %%
from ultrafastq.symmetry import dynamical_symmetry_group
from ultrafastq.symmetry.noisy_chirality import noisy_chiral_channels

KW = dict(max_order=6, time_steps=12)
x, y, z = np.eye(3).astype(complex)
mean = [(1, x + 1j * y), (3, z)]
noises = {"amplitude of w": [(1, x + 1j * y)], "amplitude of 3w": [(3, z)], "w, other helicity": [(1, x - 1j * y)],
          "3w along x": [(3, x)], "2w along z (a second-harmonic leak)": [(2, z)], "2w along x": [(2, x)]}
chiral = {}
for name, noise in noises.items():
    res = noisy_chiral_channels(mean, noise, q_max=10, **KW)
    chiral[name] = res
    print(f"{name:36s} chiral-only {res['chiral_only']}: protected {res['protected']}, opened {res['opened']}")

rng_pol = np.random.default_rng(5)
keeps_inversion = []
for _ in range(4):                                    # odd-harmonic modes of random polarization at a finite amplitude
    m_f = int(rng_pol.choice([1, 3, 5]))
    e_f = rng_pol.standard_normal(3) + 1j * rng_pol.standard_normal(3)
    comps = dict(mean)
    comps[m_f] = comps.get(m_f, 0 * x) + (0.3 + 0.2j) * e_f
    group = dynamical_symmetry_group(list(comps.items()), **KW)
    keeps_inversion.append(any(np.allclose(g["R"], -np.eye(3)) and abs(g["tau"] - 0.5) < 1e-12 for g in group))
print(f"inversion with a half-period shift survives four random odd-harmonic perturbations: {keeps_inversion}")

# %% [markdown]
# ## Checks
#
# The first-order response is linear within 2 % at the even orders; absorption dominates emission at H2 and H4; the
# vacuum gives exactly $|\chi_-|^2$, which the semiclassical route misses; a coherent mode gives
# $|\chi_+\alpha + \chi_-\alpha^*|^2 + |\chi_-|^2$; the squeezing angle spans $|\chi_+|^2 n + |\chi_-|^2(n+1) \pm
# 2\sinh r\cosh r|\chi_+\chi_-|$; the Wigner route agrees within 1 % of $|\chi_+|^2 + |\chi_-|^2$, its sampling scale
# (the validation record `molecules` holds the same test with generic $\chi_\pm$); a $3\omega$ colour leaves the even
# orders below 1 % of the $2\omega$ response;
# the noise analysis reproduces the record `chiral_channels_under_noise`; the H2+ response follows the quadrature algebra, with
# the thermal value of the record `molecules` at H30 (24.9).

# %%
for q in (2, 4, 6):
    assert abs(B_cos2[q - 1] - B_cos[q - 1]) / abs(B_cos[q - 1]) < 0.02
assert abs(chi_p[1]) > abs(chi_m[1]) and abs(chi_p[3]) > abs(chi_m[3])
for q in (2, 4, 6):
    k = q - 1
    assert np.isclose(table["vacuum"][0][q] * abs(B0[neighbour[q] - 1]) ** 2, abs(chi_m[k]) ** 2)
    assert table["vacuum"][1][q] == 0.0
    coh = abs(chi_p[k] + chi_m[k]) ** 2 + abs(chi_m[k]) ** 2
    assert np.isclose(table["coherent, alpha = 1"][0][q] * abs(B0[neighbour[q] - 1]) ** 2, coh)
    n_sq, sc = np.sinh(r_big) ** 2, np.sinh(r_big) * np.cosh(r_big)
    base = abs(chi_p[k]) ** 2 * n_sq + abs(chi_m[k]) ** 2 * (n_sq + 1)
    assert np.isclose(steer[q][0], base - 2 * sc * abs(chi_p[k] * chi_m[k]), rtol=1e-3)
    assert np.isclose(steer[q][1], base + 2 * sc * abs(chi_p[k] * chi_m[k]), rtol=1e-3)
scale = abs(cp) ** 2 + abs(cm) ** 2                  # the natural scale of the sampled average
assert all(abs(w - e) < 0.01 * scale for w, e in routes.values())
assert all(v < 1e-2 for v in ratio_3w.values()) and min(ratio_3w.values()) < 1e-3
assert chiral["amplitude of w"]["protected"] == [2, 4, 6, 8, 10] and chiral["3w along x"]["protected"] == [2, 4, 6, 8, 10]
assert chiral["w, other helicity"]["protected"] == [2, 4, 6, 8, 10]
assert chiral["2w along z (a second-harmonic leak)"]["opened"] == [2, 4, 6, 8, 10]
assert all(keeps_inversion)
assert np.allclose(mol["chi_plus"], (mol["B_cos"] - 1j * mol["B_sin"]) / 2) and np.allclose(mol["chi_minus"], (mol["B_cos"] + 1j * mol["B_sin"]) / 2)
assert np.all(mol_thermal > 1) and abs(mol_thermal[1] - 24.9) < 0.1 and np.all(mol_low < 1)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A weak quantum $2\omega$ mode opens the even harmonics of an inversion-symmetric atom at first order; three pairs of
#   TDSE runs give $\chi_\pm$, with the emission amplitude taken as $\int a\,e^{+i\Omega t}dt$.
# - Vacuum alone seeds the even harmonics through $|\chi_-|^2$ (a $2\omega$ photon emitted with the harmonic), which a
#   semiclassical average misses; squeezed vacuum steers them with its angle; the Wigner route reproduces the operator
#   result exactly for linear response. `h2plus_even_harmonic_response` gives the same quantities for H2+ from stored runs.
# - Noise confined to odd harmonics keeps inversion with a half-period shift and can never open even orders, which
#   protects the even chiral-only channels of $\omega + 3\omega$ chiral spectroscopy; a $2\omega$ leak opens them.
# - The quantum state of the harmonics of linearly driven atoms in general: [chapter 2](../02_quantum_hhg/README.md).
#   Next: designing with these rules ([9.13](13_designing_with_selection_rules.ipynb)).
