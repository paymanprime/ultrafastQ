# %% [markdown]
# A **cylindrical vector beam** is linearly polarized at every point, but the direction of that polarization turns around
# the beam axis: along the radius for a radially polarized beam, around it for an azimuthally polarized one. In the
# circular basis $\hat e_\pm = (\hat x \pm i\hat y)/\sqrt2$ the radial direction is
#
# $$\hat r = \cos\phi\,\hat x + \sin\phi\,\hat y = \tfrac{1}{\sqrt2}\left(e^{-i\phi}\,\hat e_+ + e^{+i\phi}\,\hat e_-\right),$$
#
# so the beam is a superposition of spin $\sigma = +1$ with orbital angular momentum $\ell = -1$ and $\sigma = -1$ with
# $\ell = +1$: spin and orbit are not separable, and each component has total angular momentum $J_z = \sigma + \ell = 0$.
# This notebook builds such beams from Laguerre-Gauss modes, follows $J_z$ into their harmonics, and then treats the two
# spin-orbit modes as quantum modes: their Stokes statistics, and the difference between the classical
# non-separability of a vector beam and quantum entanglement.
#
# **You will learn**
# - the spin-orbit decomposition of radial and azimuthal beams (`vector_beam_decomposition`) and how to check it on a grid;
# - why the harmonics of a vector beam keep its vector class and carry $\ell = \mp 1$, not $\mp q$;
# - the Stokes means and variances of a Gaussian quantum vector beam, polarization squeezing, and when a vector beam is
#   quantum-entangled rather than only non-separable.
#
# Library modules used: `ultrafastq.structured_light`, `ultrafastq.gaussian_multimode`, `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# ## 1. Spin-orbit decomposition, checked on a grid
#
# `vector_beam_decomposition(kind)` lists the circular components (helicity $\sigma$, OAM $\ell$, weight, phase) of a
# radial or azimuthal beam. Adding the corresponding $\mathrm{LG}_{0,\ell}$ modes (`lg_mode`) with those weights and
# phases on a Cartesian grid gives a field whose direction must be $\hat r$ (radial) or $\hat\phi$ (azimuthal) at every
# point.

# %%
from ultrafastq.structured_light import lg_mode, vector_beam_decomposition

xs = np.linspace(-2.5, 2.5, 201)                     # transverse coordinates in units of the waist
X, Y = np.meshgrid(xs, xs, indexing="xy")
Rr, Phi = np.hypot(X, Y), np.arctan2(Y, X)
e_plus, e_minus = np.array([1, 1j]) / np.sqrt(2), np.array([1, -1j]) / np.sqrt(2)
r_hat = np.stack([np.cos(Phi), np.sin(Phi)])
phi_hat = np.stack([-np.sin(Phi), np.cos(Phi)])


def build(kind, radius, angle):
    """The complex field (2, ...) of a cylindrical vector beam from its circular components, on any (r, phi) grid."""
    E = np.zeros((2,) + radius.shape, complex)
    for c in vector_beam_decomposition(kind)["components"]:
        e = e_plus if c["sigma"] > 0 else e_minus
        E += np.sqrt(c["weight"]) * np.exp(1j * c["phase"]) * lg_mode(radius, angle, 0, c["l"])[None] * e[:, None, None]
    return E


beams = {kind: build(kind, Rr, Phi) for kind in ("radial", "azimuthal")}
for kind, E in beams.items():
    dec = vector_beam_decomposition(kind)
    comps = ", ".join(f"(sigma {c['sigma']:+d}, l {c['l']:+d}, phase {c['phase']:.2f})" for c in dec["components"])
    along_r = np.abs(np.sum(E * r_hat, axis=0))
    along_phi = np.abs(np.sum(E * phi_hat, axis=0))
    scale = np.abs(E).max()
    print(f"{kind:9s}: {comps}; total J_z = {dec['total_jz']:+.0f}")
    print(f"{'':9s}  largest |E . r_hat| = {along_r.max() / scale:.2e}, largest |E . phi_hat| = {along_phi.max() / scale:.2e} "
          f"(relative to the peak field)")

# %% [markdown]
# The measurement of §1–2 as a setup: a radial vector beam, drawn with `vector_beam_decomposition` ($\sigma = +1$
# with $\ell = -1$ and $\sigma = -1$ with $\ell = +1$, so $J_z = 0$), drives a gas whose harmonics keep the vector
# class (§2), and a half-wave plate and a polarizer before a detector analyse their polarization. The gas, the
# plate, the polarizer and the detector are grey: §2's response is the notebook's own saturable model, and the
# Stokes parameters are computed on the grid.

# %%
viz.setup(viz.modelled("radial vector beam", by="ultrafastq.structured_light.vector_beam_decomposition",
                       glyph="vector_beam", gives=("driver",), kind="radial"),
          viz.optics.element("gas", glyph="gas_jet", takes=("driver",), gives=("harmonic",)),
          viz.optics.half_wave_plate(), viz.optics.polarizer(),
          viz.optics.element("Stokes detector", glyph="photodiode", takes=("harmonic",)))

# %% [markdown]
# The two beams as the `polarization_map` view draws them from `stokes_map`, over the ±2.5 $w_0$ of the grid above:
# the polarization ellipses on the intensity, linear everywhere, along the radius for the radial beam and around the
# axis for the azimuthal one.

# %%
display(viz.mechanism(name="polarization_map", kind="radial", extent=2.5),
        viz.mechanism(name="polarization_map", kind="azimuthal", extent=2.5))

# %% [markdown]
# A bucket detector sees no polarization: integrated over the cross-section, the Stokes parameters $S_1, S_2, S_3$ of
# either beam vanish, although every point is fully polarized (local degree of polarization one). That is the classical
# non-separability of spin and orbit.

# %%
def stokes(E):
    Ex, Ey = E
    return np.stack([np.abs(Ex) ** 2 + np.abs(Ey) ** 2, np.abs(Ex) ** 2 - np.abs(Ey) ** 2,
                     2 * np.real(np.conj(Ex) * Ey), 2 * np.imag(np.conj(Ex) * Ey)])


for kind, E in beams.items():
    S = stokes(E)
    total = S.sum(axis=(1, 2))
    bright = S[0] > 0.05 * S[0].max()
    dop = np.sqrt(S[1] ** 2 + S[2] ** 2 + S[3] ** 2)[bright] / S[0][bright]
    print(f"{kind:9s}: beam-integrated /S0 = {np.round(total[1:] / total[0], 12).tolist()}, "
          f"local degree of polarization {dop.min():.12f} to {dop.max():.12f}")

# %% [markdown]
# ## 2. Harmonics keep the vector class: $J_z$ is conserved, not $\ell$ times $q$
#
# At each point the radial beam is linearly polarized along $\hat r$ with amplitude $A(r)$. An isotropic atom answers a
# linear field along the same line, so its $q$-th harmonic dipole is $h_q(A(r))\,\hat r$ for some response $h_q$: the
# harmonic is again radially polarized (`harmonic_preserves_class`). Its circular components then carry $\ell = -1$ and
# $+1$, exactly like the driver's: $q$ driver photons with $J_z = 0$ make a harmonic photon with $J_z = 0$. Below, the
# odd harmonics of a model saturable response $\tanh(E/E_s)$ are computed point by point over one optical cycle, split
# into helicities and decomposed by a Fourier transform in $\phi$.

# %%
rp = np.linspace(0.0, 2.5, 120)                        # a polar grid for the azimuthal decomposition
pp = np.linspace(0, 2 * np.pi, 128, endpoint=False)
RP, PP = np.meshgrid(rp, pp, indexing="ij")
r_hat_polar = np.stack([np.cos(PP), np.sin(PP)])
A = np.real(np.sum(build("radial", RP, PP) * r_hat_polar, axis=0))   # the signed radial amplitude A(r)
n_t = 64
wt = 2 * np.pi * np.arange(n_t) / n_t
E_sat = 0.3 * np.abs(A).max()
response = np.tanh(A[None] * np.cos(wt)[:, None, None] / E_sat)      # scalar response along r_hat, over one cycle
ells = np.fft.fftfreq(pp.size, 1.0 / pp.size).astype(int)
harmonic_oam = {}
for q in (3, 5, 7):
    hq = np.sum(response * np.exp(1j * q * wt)[:, None, None], axis=0) / n_t   # q-th Fourier coefficient
    dq = hq[None] * r_hat_polar                                                 # the harmonic dipole, along r_hat
    rows = {}
    for name, e in (("sigma+", e_plus), ("sigma-", e_minus)):
        comp = np.conj(e[0]) * dq[0] + np.conj(e[1]) * dq[1]
        pw = np.sum(np.abs(np.fft.fft(comp, axis=1) / pp.size) ** 2 * RP, axis=0)
        rows[name] = (ells[np.argmax(pw)], pw.max() / pw.sum())
    harmonic_oam[q] = rows
    print(f"H{q}: sigma+ part has OAM {rows['sigma+'][0]:+d} ({rows['sigma+'][1]:.6f} of its power), "
          f"sigma- part OAM {rows['sigma-'][0]:+d} ({rows['sigma-'][1]:.6f}); a scalar vortex rule would give -/+{q}")

# %% [markdown]
# ## 3. Quantum vector beams: Stokes statistics of two spin-orbit modes
#
# Treat the two spin-orbit modes of the beam, $(H, \ell_+)$ and $(V, \ell_-)$, as quantum modes in a two-mode Gaussian
# state (`gaussian_multimode.MultimodeGaussianState`). `vector_beam_stokes` returns the Stokes means and the variances of
# $S_0$ and $S_1$ from the Gaussian (Isserlis) moments; `stokes_covariance` (Korolkova et al., Phys. Rev. A 65, 052306
# (2002)) returns every Stokes mean and variance from the photon-number covariance machinery, so the two routes can be
# compared. Coherent light sits at the shot-noise level, $\mathrm{Var}(S_k) = \langle S_0\rangle$ for every $k$;
# **polarization squeezing** is a variance below it.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.structured_light import spin_orbit_entanglement, stokes_covariance, vector_beam_stokes

print(f"reference: {get_benchmark('korolkova2002').paper}")
r = 0.5
coherent = MultimodeGaussianState.vacuum(2).displace([5.0, 5.0])
twin = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
bright_twin = MultimodeGaussianState(twin.mean + np.array([5.0, 0.0, 5.0, 0.0]), twin.cov)
states = {"coherent, balanced": coherent, "two-mode squeezed vacuum": twin, "bright two-mode squeezed": bright_twin}
summary = {}
for name, st in states.items():
    vb, sc, so = vector_beam_stokes(st), stokes_covariance(st), spin_orbit_entanglement(st)
    summary[name] = (vb, sc, so)
    print(f"{name}:")
    v1, v1b = np.round(sc["S1_var"], 9) + 0.0, np.round(vb["var_S1"], 9) + 0.0         # + 0.0 turns -0.0 into 0.0
    print(f"   <S0> = {sc['S0_mean']:.3f}; Var S1 = {v1:.3f} (vector_beam_stokes {v1b:.3f}), "
          f"Var S2 = {sc['S2_var']:.3f}, Var S3 = {sc['S3_var']:.3f}; polarization squeezed: {sc['polarization_squeezed']}")
    print(f"   classical non-separability {so['classical_nonseparability']:.3f}, "
          f"log-negativity {so['log_negativity']:.4f} (quantum entangled: {so['quantum_entangled']})")

# %% [markdown]
# The balanced coherent beam is maximally non-separable as a classical field, yet its two modes are in a product state:
# no quantum entanglement. Two-mode squeezing between the spin-orbit modes creates real entanglement, with the
# log-negativity $E_N = 2r/\ln 2$ bits, and perfect photon-number correlations, $\mathrm{Var}(S_1) = 0$. Displaced to
# a bright beam with $2|\alpha|^2$ coherent photons, its $S_1$ fluctuations come from the squeezed quadrature difference
# $x_H - x_V$: $\mathrm{Var}(S_1) = 2|\alpha|^2 e^{-2r}$, below the shot noise $\langle S_0\rangle$. That is a
# polarization-squeezed vector beam, the property the validation record `korolkova2002` checks.
#
# ## Checks
#
# The beams are radial or azimuthal to round-off and have $J_z = 0$; the beam-integrated Stokes vector vanishes with
# unit local polarization; the harmonics carry $\ell = -1$ in $\sigma_+$ and $+1$ in $\sigma_-$; the two Stokes routes
# agree; coherent light is at shot noise; $E_N = 2r/\ln 2$; the bright twin beam is polarization squeezed with
# $\mathrm{Var}(S_1) = 2|\alpha|^2 e^{-2r}$.

# %%
for kind, E in beams.items():
    scale = np.abs(E).max()
    wrong = phi_hat if kind == "radial" else r_hat
    assert np.abs(np.sum(E * wrong, axis=0)).max() / scale < 1e-12
    dec = vector_beam_decomposition(kind)
    assert dec["total_jz"] == 0 and all(c["l"] == -c["sigma"] for c in dec["components"])
    S = stokes(E).sum(axis=(1, 2))
    assert np.all(np.abs(S[1:] / S[0]) < 1e-12)
for q, rows in harmonic_oam.items():
    assert rows["sigma+"][0] == -1 and rows["sigma-"][0] == +1
    assert rows["sigma+"][1] > 0.999 and rows["sigma-"][1] > 0.999
for name, (vb, sc, so) in summary.items():
    assert np.isclose(vb["var_S1"], sc["S1_var"], atol=1e-9) and np.isclose(vb["S0"], sc["S0_mean"])
vb, sc, so = summary["coherent, balanced"]
assert all(np.isclose(sc[f"S{k}_var"], sc["S0_mean"]) for k in (1, 2, 3))
assert so["log_negativity"] == 0 and np.isclose(so["classical_nonseparability"], 1.0)
assert np.isclose(summary["two-mode squeezed vacuum"][2]["log_negativity"], 2 * r / np.log(2))
assert abs(summary["two-mode squeezed vacuum"][1]["S1_var"]) < 1e-9
vb, sc, so = summary["bright two-mode squeezed"]
n_coherent = 2 * (5.0**2 / 2)                          # quadrature displacement 5 per mode: |alpha|^2 = 12.5 each
assert sc["polarization_squeezed"] and np.isclose(sc["S1_var"], n_coherent * np.exp(-2 * r), rtol=1e-9)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Radial and azimuthal beams are the spin-orbit superpositions $(\sigma_\pm, \ell_\mp)$ with $J_z = 0$; they look
#   unpolarized to a bucket detector although every point is fully polarized.
# - Their harmonics in an isotropic medium keep the vector class: $J_z = 0$ is conserved, so the harmonic's circular
#   components carry $\ell = \mp 1$, not $\mp q$ (compare the scalar vortices of [9.5](05_vortex_beams_oam.ipynb)).
# - As quantum modes, a classical vector beam is non-separable but not entangled; two-mode squeezing between the
#   spin-orbit modes makes it entangled and polarization squeezed.
# - Next: vortices in the space-time plane ([9.7](07_spatiotemporal_modes.ipynb)); Stokes statistics of a quantum
#   two-polarization driver of harmonics ([9.11](11_bicircular_quantum_leakage.ipynb)).
