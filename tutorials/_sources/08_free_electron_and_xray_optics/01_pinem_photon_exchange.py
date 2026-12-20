# %% [markdown]
# A fast electron that flies past an illuminated nanostructure can absorb and emit photons of the optical near field.
# This is photon-induced near-field electron microscopy (PINEM). After the interaction the electron's energy spectrum
# is a comb of sidebands at $E_0 + k\hbar\omega$, and for a classical light field the weight of sideband $k$ is
#
# $$P_k = |J_k(2|g|)|^2, \qquad g = \frac{e}{\hbar\omega}\int dz\, e^{-i\omega z/v} E_z(z),$$
#
# with $J_k$ the Bessel function, $v$ the electron speed and $E_z$ the amplitude of the field component along the
# electron's path in the convention $E(z,t) = E_z(z)e^{-i\omega t} + \mathrm{c.c.}$, half the peak amplitude of the
# real field (García de Abajo, Asenjo-Garcia and Kociak, Nano Lett. 10, 1859 (2010)). The coupling $g$ is the Fourier component
# of the near field at the wave vector $\omega/v$. A free plane wave cannot supply it, so the exchange needs a
# structure that confines the light. This notebook builds the comb from a field profile and looks at it as an
# experiment would.
#
# **You will learn**
# - how `pinem_coupling_from_field` turns a near-field profile into the coupling $g$, and what phase matching means;
# - the Bessel comb of `pinem_amplitudes`, its sum rule, its width $\sqrt2|g|$ and its classical edge at $\pm2|g|$;
# - the ladder operator `pinem_operator`: unitary, with couplings that add when interactions follow each other;
# - what a spectrometer of finite energy resolution records, with `povm.electron_spectrometer.ElectronSpectrometer`.
#
# Library modules used: `ultrafastq.dynamics` (the PINEM functions of `engines` and `electron_tomography`),
# `ultrafastq.povm.electron_spectrometer`, `ultrafastq.units`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
import ultrafastq as uq
from ultrafastq import units
from ultrafastq.drivers import CoherentDriver
from ultrafastq.dynamics import pinem_amplitudes, pinem_coupling_from_field, pinem_operator
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The electron and the light
#
# The library works in atomic units ($\hbar = m_e = e = 1$, speed of light $c = 137.036$). We take 100 keV electrons,
# as in a transmission electron microscope, and 800 nm light ($\hbar\omega = 1.55$ eV). The relativistic speed follows
# from the kinetic energy $T$ through $\gamma = 1 + T/m_ec^2$ and $v = c\sqrt{1 - 1/\gamma^2}$. One length sets the
# phase matching: the distance $2\pi v/\omega$ that the electron travels during one optical period.

# %%
C_AU = 137.035999                                  # speed of light in atomic units (1/alpha)
MC2_KEV = 510.99895                                # electron rest energy
T_keV = 100.0
gamma_e = 1.0 + T_keV / MC2_KEV
v = C_AU * np.sqrt(1.0 - 1.0 / gamma_e**2)          # electron speed (a.u.)
omega, _ = units.energy_to_au("1.5498 eV")         # photon energy of 800 nm light (a.u.)
nm = units.length_to_au("1 nm")[0]                 # bohr per nanometre
hw_eV = omega * units.AU_ENERGY_EV

print(f"electron: T = {T_keV:.0f} keV, gamma = {gamma_e:.4f}, v = {v / C_AU:.4f} c = {v:.2f} a.u.")
print(f"light: hbar*omega = {hw_eV:.4f} eV, omega = {omega:.5f} a.u.")
print(f"distance travelled per optical period 2 pi v/omega = {2 * np.pi * v / omega / nm:.0f} nm")

# %% [markdown]
# The PINEM experiment of this notebook as a setup: the 100 keV electrons and the 800 nm light meet at a near-field
# structure, here of coupling $|g| = 2$ (the moderate coupling of §3 and the comb of §5), and the electrons'
# energies are recorded by the spectrometer of §5 (efficiency 0.8, an rms resolution of 0.3 eV, the class's absolute
# resolution here on the energy axis, as §5 uses it, 400 background counts in a window of ±12 eV). The electrons and
# the near field are drawn in colour with the functions that model them: `pinem_coupling_from_field` takes the
# electron's speed, `pinem_amplitudes` the coupling and the 30 sidebands on each side.

# %%
viz.setup((viz.modelled("electrons, 100 keV", by="ultrafastq.dynamics.pinem_coupling_from_field",
                        glyph="electron_gun", gives=("electron",), v=f"{v / C_AU:.3f} c"),
           CoherentDriver(name="800 nm light")),
          viz.modelled("near field", by="ultrafastq.dynamics.pinem_amplitudes", glyph="near_field_structure",
                       takes=("electron", "driver"), gives=("electron",), g=2.0, n_max=30),
          ElectronSpectrometer(efficiency=0.8, resolution=0.3, background_per_delay=400.0, window=(-12.0, 12.0)),
          run=dict(omega=omega))

# %% [markdown]
# ## 2. Phase matching: the coupling from a near-field profile
#
# Take a near field localized along the electron's path with a peak of $E_0 = 10^8$ V/m,
# $E(z,t) = E_0 e^{-z^2/w^2}\cos\omega t$, so that $E_z(z) = (E_0/2)\,e^{-z^2/w^2}$. Its coupling has the closed form
# $|g| = (E_0/2\omega)\sqrt{\pi}\,w\,e^{-(\omega w/2v)^2}$: a narrow field is too weak, and a wide one averages out
# because the electron sees it oscillate. The best width is $w^* = \sqrt2\,v/\omega$. The comb of §3 ends at
# $k = \pm2|g|$, and that edge is the largest energy the real field gives a classical electron, the work
# $e\,|\int dz\, E_0 e^{-z^2/w^2}\cos(\omega z/v + \varphi)|$ at the best arrival phase $\varphi$, in units of
# $\hbar\omega$: the cell computes both. For contrast, a uniform field of the same peak over a length $L$ never builds
# up a coupling: $|g| = (vE_0/\omega^2)|\sin(\omega L/2v)|$, which vanishes whenever $L$ is a multiple of $2\pi v/\omega$.

# %%
E0, _ = units.field_to_au("1e8 V/m")                      # the peak of the real field E0 exp(-z^2/w^2) cos(omega t)
Ez0 = E0 / 2                                              # its amplitude in E = E_z exp(-i omega t) + c.c.
z = np.linspace(-1500.0, 1500.0, 30001) * nm              # the electron's path, -1.5 to 1.5 um in 0.1 nm steps (bohr)
widths_nm = np.linspace(5.0, 250.0, 50)
g_num = np.array([abs(pinem_coupling_from_field(Ez0 * np.exp(-z**2 / (w * nm) ** 2), z, omega, v)) for w in widths_nm])
g_closed = Ez0 / omega * np.sqrt(np.pi) * widths_nm * nm * np.exp(-(omega * widths_nm * nm / (2 * v)) ** 2)
w_star_nm = np.sqrt(2) * v / omega / nm
g_star = abs(pinem_coupling_from_field(Ez0 * np.exp(-z**2 / (w_star_nm * nm) ** 2), z, omega, v))
print(f"peak field E0 = {E0:.3e} a.u. (1e8 V/m)")
print(f"best width w* = sqrt(2) v/omega = {w_star_nm:.1f} nm, where |g| = {g_star:.2f}")
print(f"largest relative difference to the closed form over the scan: {np.max(np.abs(g_num / g_closed - 1)):.1e}")
# the classical edge: the work of the real field on an electron arriving at the phase phi, in units of hbar omega
arrival = np.linspace(0.0, 2 * np.pi, 721)
work = np.array([-np.trapezoid(E0 * np.exp(-z**2 / (w_star_nm * nm) ** 2) * np.cos(omega * z / v + ph), z)
                 for ph in arrival]) / omega
print(f"largest classical energy change at w*: {work.max():.2f} quanta (2|g| = {2 * g_star:.2f})")

lengths_nm = np.linspace(10.0, 1400.0, 140)
g_uniform = []
for L in lengths_nm:
    zz = np.linspace(0.0, L * nm, 4001)
    g_uniform.append(abs(pinem_coupling_from_field(np.full_like(zz, Ez0), zz, omega, v)))
g_uniform = np.array(g_uniform)
L_null = 2 * np.pi * v / omega / nm
zz = np.linspace(0.0, L_null * nm, 4001)
g_null = abs(pinem_coupling_from_field(np.full_like(zz, Ez0), zz, omega, v))
print(f"uniform field: |g| <= v E0/omega^2 = {v * E0 / omega**2:.2f}; at L = 2 pi v/omega = {L_null:.0f} nm, |g| = {g_null:.1e}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6))
axes[0].plot(widths_nm, g_num, lw=2, label="pinem_coupling_from_field")
axes[0].plot(widths_nm, g_closed, "k--", lw=1, label="closed form")
axes[0].axvline(w_star_nm, color="C3", ls=":", label=r"$w^* = \sqrt{2}\,v/\omega$")
axes[0].set(xlabel="near-field width $w$ (nm)", ylabel="coupling $|g|$", title="Gaussian near field, $10^8$ V/m")
axes[0].legend(fontsize=8)
axes[1].plot(lengths_nm, g_uniform, lw=2, color="C1")
for m in (1, 2, 3):
    axes[1].axvline(m * L_null, color="k", ls=":", lw=0.8)
axes[1].set(xlabel="length $L$ of a uniform field (nm)", ylabel="coupling $|g|$", title="uniform field: no build-up")
fig.tight_layout()

# %% [markdown]
# ## 3. The Bessel comb
#
# `pinem_amplitudes(g, n_max)` returns $c_k = J_k(2|g|)e^{ik\arg g}$ for $k = -n_{\max}\dots n_{\max}$, the electron's
# amplitudes on its energy ladder after the interaction. Three couplings show the regimes: weak ($|g| = 0.5$, a zero-loss
# peak with one sideband on each side), moderate, and the strong coupling of the optimal $10^8$ V/m near field above.
# The comb is symmetric because a classical field stimulates absorption and emission equally.

# %%
N_MAX = 30
k = np.arange(-N_MAX, N_MAX + 1)
couplings = (0.5, 2.0, round(g_star, 2))
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), sharey=True)
for ax, g in zip(axes, couplings):
    P = np.abs(pinem_amplitudes(g, N_MAX)) ** 2
    ax.bar(k * hw_eV, P, width=0.8 * hw_eV, color="C0")
    ax.axvline(2 * g * hw_eV, color="C3", ls=":", lw=1)
    ax.axvline(-2 * g * hw_eV, color="C3", ls=":", lw=1)
    ax.set(xlabel=r"energy change $k\hbar\omega$ (eV)", title=f"$|g| = {g}$", xlim=(-25, 25))
    rms = np.sqrt(np.sum(P * k**2))
    print(f"|g| = {g:5.2f}: sum P_k = {P.sum():.12f}, zero-loss P_0 = {P[N_MAX]:.4f}, "
          f"rms sideband index {rms:.4f} (sqrt(2)|g| = {np.sqrt(2) * g:.4f})")
axes[0].set_ylabel("probability $P_k$")
fig.tight_layout()

# %% [markdown]
# Scanning the coupling gives the PINEM fan. The dotted lines are $k = \pm2|g|$, the largest energy change of a
# classical electron accelerated or decelerated by the field over one pass. The quantum comb spills a little beyond
# them, by a few times $(2|g|)^{1/3}$ sidebands, the width of the Airy-like edge of the Bessel function; past
# $|k| = 2|g| + 2(2|g|)^{1/3}$ almost nothing is left.

# %%
g_scan = np.linspace(0.0, 8.0, 161)
fan = np.array([np.abs(pinem_amplitudes(g, N_MAX)) ** 2 for g in g_scan])
tail = np.array([fan[i][np.abs(k) > 2 * g + 2 * (2 * g) ** (1 / 3)].sum() for i, g in enumerate(g_scan)])
fig, ax = plt.subplots(figsize=(6.4, 3.8))
mesh = ax.pcolormesh(g_scan, k, np.log10(fan.T + 1e-6), shading="nearest", cmap="magma", vmin=-4, vmax=0)
ax.plot(g_scan, 2 * g_scan, "c:", lw=1.5, label=r"$k = \pm 2|g|$")
ax.plot(g_scan, -2 * g_scan, "c:", lw=1.5)
ax.set(xlabel="coupling $|g|$", ylabel="sideband index $k$", ylim=(-22, 22), title="PINEM fan")
fig.colorbar(mesh, ax=ax, label=r"$\log_{10} P_k$")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
print(f"probability beyond |k| = 2|g| + 2(2|g|)^(1/3) over the scan: at most {tail.max():.1e}")

# %% [markdown]
# ## 4. The ladder operator
#
# `pinem_operator(g, n_max)` is the scattering matrix $U_{mn} = J_{m-n}(2|g|)e^{i(m-n)\arg g}$ on the truncated ladder.
# Applied to the zero-loss state it gives the amplitudes above. It is unitary away from the edges of the truncation,
# and because it only depends on the difference $m - n$, two interactions with nothing in between act as one whose
# coupling is the complex sum: $U(g_2)U(g_1) = U(g_1 + g_2)$. Notebook 8.2 builds Ramsey interferometry on that.

# %%
g1, g2 = 1.7 * np.exp(0.4j), 0.9 * np.exp(-1.1j)
U1, U2 = pinem_operator(g1, N_MAX), pinem_operator(g2, N_MAX)
inner = slice(10, 2 * N_MAX - 9)                    # stay away from the truncation edges
unitarity = np.max(np.abs((U1 @ U1.conj().T - np.eye(2 * N_MAX + 1))[inner, inner]))
column = np.max(np.abs(U1[:, N_MAX] - pinem_amplitudes(g1, N_MAX)))
compose = np.max(np.abs((U2 @ U1 - pinem_operator(g1 + g2, N_MAX))[inner, inner]))
print(f"U U^dagger - 1 inside the ladder: {unitarity:.1e}")
print(f"U applied to the zero-loss state vs pinem_amplitudes: {column:.1e}")
print(f"U(g2) U(g1) - U(g1 + g2): {compose:.1e}   (|g1 + g2| = {abs(g1 + g2):.3f})")

# %% [markdown]
# ## 5. What a spectrometer records
#
# An experiment does not see the delta-like comb. The zero-loss line of the electron source has a width, and the
# spectrometer adds its own. `ElectronSpectrometer` models a detector that keeps each electron with probability
# `efficiency`, smears it with a Gaussian of rms `resolution`, and records it only inside an acceptance `window`, with an
# optional uniform background. It was written for photoelectron momenta; here we use its absolute-resolution part on
# the energy axis, in eV (its relative-resolution term is defined for momenta and stays at zero). `response_matrix`
# gives the smearing on a grid, with the efficiency and the window, so the recorded spectrum is one matrix product; the
# background is additive and enters only through `detect`.

# %%
grid = np.arange(-15.0, 15.0 + 1e-9, 0.02)                # energy axis (eV)
dE = grid[1] - grid[0]
P2 = np.abs(pinem_amplitudes(2.0, N_MAX)) ** 2
lines = np.zeros_like(grid)
for kk, p in zip(k, P2):
    if abs(kk * hw_eV) < 15.0:
        lines[np.argmin(np.abs(grid - kk * hw_eV))] += p

mid = np.argmin(np.abs(grid - 0.5 * hw_eV))             # halfway between the zero-loss line and the first sideband
zero = np.argmin(np.abs(grid))
fig, ax = plt.subplots()
recorded = {}
for sigma in (0.2, 0.5, 1.0):
    R = ElectronSpectrometer(resolution=sigma).response_matrix(grid)
    recorded[sigma] = R @ lines
    ax.plot(grid, recorded[sigma] / dE, label=f"rms resolution {sigma} eV")
    print(f"sigma = {sigma} eV: recorded probability {recorded[sigma].sum():.4f}, "
          f"valley/peak ratio between k = 0 and 1: {recorded[sigma][mid] / recorded[sigma][zero]:.3f}")
ax.set(xlabel="energy change (eV)", ylabel="recorded density (1/eV)", title="$|g| = 2$ comb through a spectrometer")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The same detector applied to single electrons: draw 20,000 electrons from the comb, keep 80 % of them, smear them by
# 0.3 eV and add on average 400 uniform background counts in a $\pm12$ eV window. With an efficiency below one the
# detector draws random numbers, so it takes a seeded generator.

# %%
rng = np.random.default_rng(2026)
true_energies = rng.choice(k * hw_eV, size=20000, p=P2 / P2.sum())
det = ElectronSpectrometer(efficiency=0.8, resolution=0.3, background_per_delay=400.0, window=(-12.0, 12.0))
recorded_energies = det.detect(true_energies, rng)
ideal = ElectronSpectrometer()
print(f"ideal detector: {ideal.is_ideal}, returns the input unchanged: {ideal.detect(true_energies, rng) is true_energies}")
print(f"electrons in: {true_energies.size}, counts recorded: {recorded_energies.size} "
      f"(expected about {0.8 * np.sum(np.abs(true_energies) < 12.0) + 400:.0f})")

fig, ax = plt.subplots()
ax.hist(recorded_energies, bins=np.arange(-12.0, 12.01, 0.1), color="C2", alpha=0.8, label="recorded counts")
ax.set(xlabel="energy change (eV)", ylabel="counts per 0.1 eV", title="simulated PINEM spectrum, 20,000 electrons")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The coupling of a Gaussian near field against its closed form, the comb's edge $2|g|$ against the largest work of
# the real field on a classical electron, and the zero of a uniform field after one slippage length; the comb's sum rule, its width $\sqrt2|g|$ and its symmetry; the ladder operator against the amplitudes, its
# unitarity and the additivity of couplings; the spectrometer's efficiency, which only scales the recorded spectrum,
# and the loss of contrast between sidebands as the resolution degrades.

# %%
assert np.max(np.abs(g_num / g_closed - 1)) < 1e-6
assert abs(w_star_nm - np.sqrt(2) * v / omega / nm) < 1e-12 and 3.0 < g_star < 4.0
assert abs(work.max() / (2 * g_star) - 1) < 1e-4 and abs(work.min() / (2 * g_star) + 1) < 1e-4
assert g_null < 1e-3 * (v * E0 / omega**2) and np.all(g_uniform <= v * E0 / omega**2 * (1 + 1e-6))
for g in couplings:
    P = np.abs(pinem_amplitudes(g, N_MAX)) ** 2
    assert abs(P.sum() - 1) < 1e-12
    assert abs(np.sqrt(np.sum(P * k**2)) - np.sqrt(2) * g) < 1e-8
    assert np.allclose(P, P[::-1], atol=1e-15)
    assert np.allclose(P, jv(k, 2 * g) ** 2, atol=1e-15)
assert tail.max() < 1e-3
assert unitarity < 1e-10 and column < 1e-14 and compose < 1e-10
spec_eff = ElectronSpectrometer(efficiency=0.8, resolution=0.5).response_matrix(grid) @ lines
assert abs(spec_eff.sum() - 0.8 * recorded[0.5].sum()) < 1e-12
assert abs(recorded[0.2].sum() - lines.sum()) < 1e-6
assert recorded[0.2][mid] / recorded[0.2][zero] < 0.01 < 0.5 < recorded[1.0][mid] / recorded[1.0][zero]
assert abs(recorded_energies.size - (0.8 * np.sum(np.abs(true_energies) < 12.0) + 400)) < 250
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The PINEM coupling is the Fourier component of the near field at $\omega/v$: only light confined to about the
#   distance an electron covers in an optical period exchanges energy with it; a uniform field does not.
# - For classical light the electron leaves on a symmetric Bessel comb, $P_k = J_k^2(2|g|)$, of rms width $\sqrt2|g|$,
#   bounded by the classical energy change $\pm2|g|\hbar\omega$.
# - The ladder operator is unitary and its couplings add; a spectrometer of finite resolution blurs the comb once its rms
#   width approaches $\hbar\omega/3$.
# - Next: two interactions in sequence and the Ramsey fringes they make ([8.2](02_free_electron_ramsey.ipynb)). With quantum light the comb carries the
#   light's photon statistics ([8.5](05_qpinem_photon_statistics.ipynb)).
# - Detector models in general: [chapter 7](../07_detection_inference_evidence/README.md).
