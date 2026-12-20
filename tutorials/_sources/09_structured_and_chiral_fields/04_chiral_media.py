# %% [markdown]
# The dynamical symmetry group of a field can contain **improper** operations: reflections, the inversion, or a
# rotation combined with either, each with its time shift. An isotropic gas of achiral molecules, or a racemic mixture,
# is invariant under all of them. An isotropic gas of one enantiomer of a chiral molecule is invariant under rotations
# only. So a harmonic channel that an improper operation of the field forbids, while the proper operations allow it, is
# dark for achiral and racemic media and bright for a chiral one, with an amplitude proportional to the enantiomeric
# excess. This is the principle of chiral spectroscopy by dynamical symmetry breaking (Neufeld et al., Phys. Rev. X 9,
# 031002 (2019)): the forbidden harmonic is a zero-background measure of chirality, and the allowed harmonics in the
# same spectrum are its reference.
#
# **You will learn**
# - how `symmetry.chiral_channels` finds the channels only a chiral medium can emit;
# - the difference between an achiral field with improper symmetries and a chiral field, which has none: the synthetic
#   chiral light of the library, its complex pseudoscalar $h^{(5)}$ and its mirror image;
# - the minimal molecular model of the library: three transition dipoles, their pseudoscalar and its orientation average;
# - how a chiral field makes the two enantiomers emit different intensities, controlled by the two-colour phase;
# - how the excess is read from one spectrum, how a residual background limits it, and how much information per photon
#   the forbidden channel carries compared with ordinary circular dichroism.
#
# Library modules used: `ultrafastq.symmetry`, `ultrafastq.structured_light` (`certification`, `local_chirality`,
# `chiral_hhg_symmetry`), `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# ## 1. Channels only a chiral medium emits
#
# `chiral_channels(components, q_max)` computes the group of the field and, for every order, the dimension of the
# dipoles an achiral medium (all operations) and a chiral medium (proper operations only) may emit. Orders where the
# chiral dimension exceeds the achiral one are **chiral-sensitive**. Four fields, as $(m, \boldsymbol\varepsilon_m)$:
# - counter-rotating $\omega$-$2\omega$ (notebook 9.2): planar, so the mirror of its plane is a symmetry;
# - orthogonal linear $\omega$ along $x$ and $2\omega$ along $y$ (notebook 9.3);
# - circular $\omega$ in the $xy$ plane with $3\omega$ along the propagation axis $z$: not planar, but symmetric under
#   the inversion combined with a half-period shift (every component has odd $m$);
# - a single linear colour.

# %%
from ultrafastq.symmetry import chiral_channels

KW = dict(max_order=6, time_steps=12)
x, y, z = np.eye(3).astype(complex)
fields = {
    "w(+) + 2w(-)": [(1, (x + 1j * y) / np.sqrt(2)), (2, (x - 1j * y) / np.sqrt(2))],
    "w x + 2w y": [(1, x), (2, y)],
    "w circular + 3w z": [(1, x + 1j * y), (3, z)],
    "w linear": [(1, x)],
}
results = {name: chiral_channels(comps, 10, **KW) for name, comps in fields.items()}
for name, cc in results.items():
    dims = " ".join(f"{a}/{c}" for a, c in cc["dimensions"].values())
    print(f"{name:18s} |G| = {cc['group_size']:2d} ({cc['improper_operations']:2d} improper)  "
          f"achiral/chiral dimension, q = 1..10: {dims}")
    print(f"{'':18s} chiral-sensitive orders: {cc['chiral_sensitive']}")

# %% [markdown]
# The measurement that sections 1 and 5 describe, as a setup: the counter-rotating pair $\omega$ ($\sigma^+$) and
# $2\omega$ ($\sigma^-$), drawn with the function that computes its channels, `chiral_channels` (to $q = 10$, as
# above); an isotropic gas of one enantiomer, drawn with `forbidden_amplitude`, the amplitude of a forbidden line,
# proportional to the enantiomeric excess (§5's pure enantiomer, $ee = 1$); and a spectrometer, drawn with
# `excess_from_spectrum`, which reads the excess from the ratio of a forbidden to an allowed line and its sign from
# the sign §5 calls the forbidden line's helicity, the model's sign of the forbidden amplitude. In this collinear
# field the forbidden $3n$ lines are polarized along $z$ (the cell below): they carry no helicity in the plane and
# do not propagate forward, so a forward spectrometer does not record them; the measurement needs the noncollinear
# beams of Neufeld et al.

# %%
viz.setup(viz.modelled("counter-rotating ω (σ+) and 2ω (σ−)", by="ultrafastq.symmetry.chiral_channels",
                       glyph="two_colour_pulse", gives=("driver", "field2"), components="(1, σ+), (2, σ−)", q_max=10),
          viz.modelled("one enantiomer", by="ultrafastq.structured_light.chiral_hhg_symmetry.forbidden_amplitude",
                       glyph="chiral_medium", takes=("driver", "field2"), gives=("harmonic",), enantiomeric_excess=1.0),
          viz.modelled("spectrometer (the excess from a line ratio)",
                       by="ultrafastq.structured_light.chiral_hhg_symmetry.excess_from_spectrum", glyph="spectrometer",
                       takes=("harmonic",), gives=("signal",)))

# %% [markdown]
# In the counter-rotating field the $3n$ orders are forbidden to every achiral medium, while a chiral one emits them
# polarized along $z$, perpendicular to the plane of the field. In the orthogonal two-colour field a chiral medium
# adds a $z$ component to the odd orders. With $3\omega$ along $z$, the even orders are dark for achiral media and
# open for chiral ones. A single linear colour leaves nothing to a chiral medium alone.
#
# The rule that every medium obeys in the plane of the counter-rotating field, as the `selection_rules` view draws
# it from the field's symmetry: the orders $3k \pm 1$ with the helicities of $\omega$ and $2\omega$, and the orders
# $3k$ forbidden. The view draws the plane only: the $z$-polarized $3k$ lines of a chiral medium, which the mirror
# of the plane forbids to achiral media, are the chiral-sensitive orders printed above.

# %%
viz.mechanism(name="selection_rules", components=((1, +1), (2, -1)), n_max=10)

# %% [markdown]
# ## 2. A chiral field has no improper symmetry
#
# A field can itself be chiral. `structured_light.synthetic_chiral_field(omega, e1, e2, phase, ellipticity)` is the
# model field of Ayuso et al. (Nat. Photonics 13, 866 (2019), who call such light locally chiral):
#
# $$\mathbf F(t) = e_1\cos\omega t\,\hat x + \varepsilon e_1\sin\omega t\,\hat y + e_2\cos(2\omega t + \varphi)\,\hat z ,$$
#
# an elliptical $\omega$ in the $xy$ plane and a $2\omega$ component out of it, a three-dimensional curve that no rotation
# and time shift maps onto its mirror image. Its chirality is a complex pseudoscalar, their chiral correlation function
#
# $$h^{(5)} = \{\mathbf F^*(2\omega)\cdot[\mathbf F^*(\omega)\times\mathbf F(\omega)]\}[\mathbf F(\omega)\cdot\mathbf F(\omega)]
#   = 2i\varepsilon(1-\varepsilon^2)\,e_1^4 e_2\,e^{i\varphi}$$
#
# (`chiral_correlation`, with the Fourier vectors of $\mathbf F(t) = \mathrm{Re}\sum_m \mathbf F_m e^{-im\omega t}$, which
# the function returns as `fourier_components`). It vanishes for a single colour, for a linear $\omega$ (the field is then
# planar) and for a circular one; the default $\varepsilon = 1/\sqrt3$ makes it largest. The two-colour phase $\varphi$
# turns $h$ without changing its size, and the mirror image, $\varepsilon \to -\varepsilon$ (the reflection
# $y \to -y$) or $\varphi \to \varphi + \pi$, carries $-h$; `handedness` is the sign $\sigma_L$ in $h = i\sigma_L|h|e^{i\varphi}$.
# The group of the field has no improper operation, so achiral and chiral media share the same constraints and no channel
# is dark for one and bright for the other: such a field tells enantiomers apart by different intensities in allowed
# channels (section 4), not by a forbidden channel. The planar fields of section 1 are achiral because the mirror of their
# plane is always a symmetry.

# %%
from ultrafastq.structured_light import synthetic_chiral_field

eps_max = 1 / np.sqrt(3)
chiral_fields = {"chiral field": synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2),
                 "its mirror image (y -> -y)": synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2, ellipticity=-eps_max),
                 "linear w (planar)": synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2, ellipticity=0.0),
                 "circular w": synthetic_chiral_field(1.0, 1.0, 0.5, np.pi / 2, ellipticity=1.0),
                 "w alone": synthetic_chiral_field(1.0, 1.0, 0.0, np.pi / 2)}


def fmt(h):
    """A complex number to four decimals, without negative zeros."""
    return f"{np.round(h.real, 4) + 0.0:+.4f}{np.round(h.imag, 4) + 0.0:+.4f}i"


chiral_cc = {}
for name, f in chiral_fields.items():
    cc = chiral_cc[name] = chiral_channels(f["fourier_components"], 10, **KW)
    print(f"{name:27s} h5 = {fmt(f['chiral_correlation'])}, sigma_L = {f['handedness']:2d}; |G| = {cc['group_size']}, "
          f"improper operations {cc['improper_operations']}, chiral-sensitive orders {cc['chiral_sensitive']}")
h_phase = {phi: synthetic_chiral_field(1.0, 1.0, 0.5, phi)["chiral_correlation"] for phi in (0.0, np.pi / 2, np.pi)}
print("h5 at phi = 0, pi/2, pi: " + ", ".join(f"{fmt(h)} (|h5| = {abs(h):.4f})" for h in h_phase.values())
      + f"; closed form |h5| = 2 eps (1 - eps^2) e1^4 e2 = {2 * eps_max * (1 - eps_max**2) * 0.5:.4f}")

fig = plt.figure(figsize=(7.4, 3.6))
for k, name in enumerate(("chiral field", "its mirror image (y -> -y)")):
    E = chiral_fields[name]["field"]
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.plot(E[:, 0], E[:, 1], E[:, 2], lw=1.2, color="tab:purple")
    ax.set(xlabel="$E_x$", ylabel="$E_y$", zlabel="$E_z$", title=name)
    ax.tick_params(labelsize=6)
    ax.set_box_aspect(None, zoom=0.85)
fig.subplots_adjust(left=0.0, right=0.95, wspace=0.15)

# %% [markdown]
# ## 3. The molecule: a pseudoscalar from three transition dipoles
#
# What a field's symmetry cannot say is how strongly a given molecule emits into a chiral channel. The library's
# minimal model (`structured_light.local_chirality`) builds it from three transition dipoles that do not lie in one
# plane: their triple product $\chi = \mathbf d_1\cdot(\mathbf d_2\times\mathbf d_3)$ changes sign under a reflection,
# so the two enantiomers carry $\pm\chi$, and coplanar dipoles (an achiral molecule) give zero. Averaging the three dipole
# projections over random orientations leaves $\langle(\mathbf d_1\cdot\hat e_a)(\mathbf d_2\cdot\hat e_b)
# (\mathbf d_3\cdot\hat e_c)\rangle = \varepsilon_{abc}\,\chi/6$: one sixth of the pseudoscalar survives the
# orientation average of a gas. `rotational_average` gives the closed form and two Monte Carlo averages over random
# rotations: `monte_carlo_raw`, the $xyz$ average, and `monte_carlo`, its antisymmetrized form
# $\langle(\mathbf d_1\cdot\hat x)[(\mathbf d_2\cdot\hat y)(\mathbf d_3\cdot\hat z) - (\mathbf d_2\cdot\hat z)(\mathbf d_3\cdot\hat y)]\rangle/2$.

# %%
from ultrafastq.structured_light.local_chirality import mirror_image, molecular_pseudoscalar, rotational_average

d1, d2, d3 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.2, 0.3, 0.9])
chi = molecular_pseudoscalar(d1, d2, d3)
chi_mirror = molecular_pseudoscalar(mirror_image(d1), mirror_image(d2), mirror_image(d3))
chi_flat = molecular_pseudoscalar(d1, d2, np.array([0.2, 0.3, 0.0]))
avg = rotational_average(d1, d2, d3, n_samples=200_000, seed=1)
print(f"chi = {chi:+.3f}, mirror image {chi_mirror:+.3f}, coplanar dipoles {chi_flat:+.3f}")
print(f"orientation average: closed form chi/6 = {avg['closed_form']:.4f}; Monte Carlo over 2e5 rotations: "
      f"xyz average {avg['monte_carlo_raw']:.4f}, antisymmetrized {avg['monte_carlo']:.4f}")

# %% [markdown]
# ## 4. Enantiomers in a chiral field: different intensities, set by the two-colour phase
#
# In the chiral field the molecule's averaged pseudoscalar multiplies the field's: the enantiosensitive amplitude is
# $c = (\chi/6)\,h^{(5)}$ (`enantiosensitive_amplitude`, times the coupling of the process), and it adds to an achiral
# amplitude $a$ with opposite signs in the two enantiomers, $I_\pm = |a \pm c|^2$. `enantiosensitive_report` returns the
# contrast $(I_+ - I_-)/(I_+ + I_-) = 2\,\mathrm{Re}(a^*c)/(|a|^2 + |c|^2)$. Because $h$ is complex, the two-colour phase
# decides how the amplitudes interfere: with matched sizes $|a| = |c|$ the contrast is $-\sin\varphi$ here, complete at
# $\varphi = \pm\pi/2$ (where $h$ is real) and zero at $\varphi = 0, \pi$, where the chiral amplitude is in quadrature
# with the achiral one although the field is just as chiral. Both amplitudes are electric-dipole, so matched sizes are
# within reach; ordinary circular dichroism rests on a magnetic-dipole amplitude about $2\pi a_{\rm mol}/\lambda$
# smaller (`magnetic_dipole_dissymmetry`). `enantiosensitive_signal` evaluates any real response of $h$, here the
# intensity $|a + (\chi/6)h|^2$, on a field and on its mirror image.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.structured_light import enantiosensitive_signal
from ultrafastq.structured_light.local_chirality import enantiosensitive_report, field_pseudoscalar, magnetic_dipole_dissymmetry

ref_ayuso = get_benchmark("ayuso2019")
print(f"reference: {ref_ayuso.paper}, {ref_ayuso.reference} (doi {ref_ayuso.doi})")
a_matched = abs(chi / 6 * field_pseudoscalar(1.0, 1.0, np.pi / 2))        # |a| = |c| for e1 = e2 = 1
phis = np.linspace(0, 2 * np.pi, 121)
enantiomers = {+1: (d1, d2, d3), -1: tuple(mirror_image(d) for d in (d1, d2, d3))}      # +chi and -chi
contrast = {sign: np.array([enantiosensitive_report(*dips, phase=ph, achiral_amplitude=a_matched)["contrast"] for ph in phis])
            for sign, dips in enantiomers.items()}
report = enantiosensitive_report(d1, d2, d3, achiral_amplitude=a_matched)
quadrature = enantiosensitive_report(d1, d2, d3, phase=0.0, achiral_amplitude=a_matched)
cd_g = magnetic_dipole_dissymmetry(800.0, 0.5)["g"]
print(f"phi = pi/2: h5 = {report['field_pseudoscalar'].real:+.4f}, chiral amplitude {report['chiral_amplitude'].real:+.4f} "
      f"against achiral {a_matched:.4f}: contrast {report['percent']:.1f} %")
print(f"phi = 0: contrast {quadrature['percent']:.1e} % (amplitudes in quadrature); circular dichroism of a 0.5 nm "
      f"molecule at 800 nm: {50 * cd_g:.2f} %")


def response(h):
    """A real signal of the field's pseudoscalar: the intensity of interfering achiral and chiral amplitudes."""
    return abs(a_matched + chi / 6 * h) ** 2


sig = {name: enantiosensitive_signal(response, chiral_fields[name]) for name in ("chiral field", "its mirror image (y -> -y)")}
for name, out in sig.items():
    print(f"{name:27s} signal {out['signal_left']:.5f}, in the mirror image of this field {out['signal_right']:.5f}: "
          f"g = {out['dissymmetry']:+.3f}")

fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.plot(phis / np.pi, 100 * contrast[+1], label=r"enantiomer $+\chi$")
ax.plot(phis / np.pi, 100 * contrast[-1], "--", label=r"enantiomer $-\chi$")
ax.set(xlabel=r"two-colour phase $\varphi$ ($\pi$)", ylabel="contrast (%)",
       title=r"Matched amplitudes: the phase of $h^{(5)}$ sets the contrast")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Reading the enantiomeric excess from one spectrum
#
# `chiral_hhg_symmetry.forbidden_amplitude` multiplies the orientation-averaged pseudoscalar by the enantiomeric
# excess $ee$ (and by the field's coupling to the channel, set to one here), while `allowed_amplitude` does not depend
# on the excess. With a pure-enantiomer ratio $a^2 = I_f/I_a$ and a residual background $b^2$ (what remains in the
# forbidden channel without any chirality, for instance the envelope leakage of notebooks 9.2 and 9.3), the measured
# ratio is $I_f/I_a = a^2\,ee^2 + b^2$, and `excess_from_spectrum` returns $|ee| = \sqrt{(I_f/I_a)/a^2}$ with the sign from
# the helicity of the forbidden line. The reference reports chiral-achiral signal levels up to 99 %:
# `background_for_signal` turns a level into the background amplitude it allows, $b/a = \sqrt{(1-s)/(1+s)}$.

# %%
from ultrafastq.structured_light.chiral_hhg_symmetry import (
    allowed_amplitude,
    background_for_signal,
    chiral_achiral_signal,
    excess_floor,
    excess_from_spectrum,
    forbidden_amplitude,
    helicity,
)

ref = get_benchmark("neufeld2019")
print(f"reference: {ref.paper} (doi {ref.doi})")
a = forbidden_amplitude(d1, d2, d3, enantiomeric_excess=1.0) / allowed_amplitude()
b = background_for_signal(0.99) * a
print(f"pure enantiomer: forbidden/allowed amplitude a = {a:.3f} (intensity {a**2:.4f}); racemic: "
      f"{forbidden_amplitude(d1, d2, d3, enantiomeric_excess=0.0):.1f}")
print(f"a 99 % signal level allows a background b/a = {b / a:.4f}; check: signal "
      f"{chiral_achiral_signal(a, b):.4f}; excess floor {excess_floor(b / a):.3f}")
print(f"helicity of the forbidden line: {helicity(d1, d2, d3, enantiomeric_excess=0.4):+d} for ee = +0.4, "
      f"{helicity(d1, d2, d3, enantiomeric_excess=-0.4):+d} for ee = -0.4")

ee_true = np.linspace(-1, 1, 81)
ratio = a**2 * ee_true**2 + b**2
ee_read = np.array([excess_from_spectrum(r, 1.0, a**2, helicity_sign=np.sign(e) or 1) for r, e in zip(ratio, ee_true)])
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.plot(ee_true, ee_read, label="read from the spectrum")
ax.plot(ee_true, ee_true, "k:", lw=1, label="true")
ax.axvspan(-excess_floor(b / a), excess_floor(b / a), color="grey", alpha=0.2, label="below the background floor")
ax.set(xlabel="true enantiomeric excess", ylabel="excess read from $I_f/I_a$", title="One-spectrum excess retrieval")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Above the floor $|ee| \approx b/a$ the retrieval is unbiased; below it the background dominates the forbidden line and
# the reading saturates at the floor. The sign comes from the helicity, which the chirality alone sets.
#
# ## 6. Information per photon: forbidden channel against circular dichroism
#
# How many detected photons does it take to know the excess to $\pm 0.01$? For the forbidden channel, the Fisher
# information per photon of the reference line is $F = (\partial_{ee} f)^2/f$ with $f = a^2ee^2 + b^2$
# (`excess_fisher_per_photon`). Ordinary circular dichroism rests on a magnetic-dipole amplitude, smaller than the
# electric one by about $2\pi a_{\rm mol}/\lambda$, with a dissymmetry $g$ (`magnetic_dipole_dissymmetry`) and
# $F = g^2/4$ per photon (`dichroism_fisher_per_photon`).

# %%
from ultrafastq.structured_light.chiral_hhg_symmetry import (
    dichroism_fisher_per_photon,
    excess_fisher_per_photon,
    photons_for_excess_precision,
)
from ultrafastq.structured_light.local_chirality import magnetic_dipole_dissymmetry

cd = magnetic_dipole_dissymmetry(800.0, 0.5)              # 800 nm light, a 0.5 nm molecule
F_cd = dichroism_fisher_per_photon(cd["g"])
ee_grid = np.linspace(0.005, 1.0, 200)
fig, ax = plt.subplots(figsize=(6.0, 3.6))
for b2 in (0.0, b**2, 10 * b**2):
    F = [excess_fisher_per_photon(e, chiral_ratio=a**2, background_ratio=b2) for e in ee_grid]
    ax.loglog(ee_grid, F, label=f"forbidden channel, $b^2 = {b2:.1e}$")
ax.axhline(F_cd, color="k", ls="--", label=f"circular dichroism, $g = {cd['g']:.4f}$")
ax.set(xlabel="enantiomeric excess", ylabel="Fisher information per photon", ylim=(1e-6, 1))
ax.legend(fontsize=7)
fig.tight_layout()
for e in (0.5, 0.05):
    n_f = photons_for_excess_precision(excess_fisher_per_photon(e, chiral_ratio=a**2, background_ratio=b**2))
    print(f"ee = {e}: photons for +-0.01: forbidden channel {n_f:.2e}, circular dichroism {photons_for_excess_precision(F_cd):.2e}")

# %% [markdown]
# Because both amplitudes in the forbidden channel are electric-dipole, the information per photon exceeds that of
# circular dichroism by three orders of magnitude, as long as the excess stays above the background floor; below it the
# information falls as $ee^2$. These are the reference's arguments with the library's minimal molecular model: the
# molecular response is not computed from first principles (the validation suite lists that as missing: the 3D solver
# has no chiral molecule).
#
# ## Checks
#
# The chiral-sensitive orders of the four fields, as the validation record `neufeld2019` holds them; for the synthetic
# chiral field no improper operation and no chiral-sensitive channel, $h^{(5)}$ against its closed form, the same size at
# every phase and $-h$ for the mirror image (as the record `ayuso2019` checks), and improper operations with $h = 0$ for
# the planar, circular and one-colour fields; the molecular pseudoscalar's sign flip and its orientation average (both
# Monte Carlo estimates within 2 %); the contrast $-\sin\varphi$ for matched amplitudes, opposite for the enantiomers,
# and opposite dissymmetries for the field and its mirror image; the forbidden amplitude, linear in the excess and zero
# for racemic media; the 99 % level and its 7 % background; the unbiased retrieval above the floor; and the advantage
# over circular dichroism.

# %%
assert results["w(+) + 2w(-)"]["chiral_sensitive"] == [3, 6, 9]
assert results["w x + 2w y"]["chiral_sensitive"] == [1, 3, 5, 7, 9]
assert results["w circular + 3w z"]["chiral_sensitive"] == [2, 4, 6, 8, 10]
assert results["w linear"]["chiral_sensitive"] == []
assert all(r["improper_operations"] > 0 for r in results.values())
for name in ("chiral field", "its mirror image (y -> -y)"):
    assert chiral_cc[name]["improper_operations"] == 0 and chiral_cc[name]["chiral_sensitive"] == []
h_chiral = chiral_fields["chiral field"]["chiral_correlation"]
assert abs(h_chiral - 2j * eps_max * (1 - eps_max**2) * 0.5 * np.exp(1j * np.pi / 2)) < 1e-15
assert abs(chiral_fields["its mirror image (y -> -y)"]["chiral_correlation"] + h_chiral) < 1e-15
assert chiral_fields["chiral field"]["handedness"] == -chiral_fields["its mirror image (y -> -y)"]["handedness"] == 1
assert all(abs(abs(h) - abs(h_chiral)) < 1e-15 for h in h_phase.values()) and abs(h_phase[np.pi] + h_phase[0.0]) < 1e-15
for name in ("linear w (planar)", "circular w", "w alone"):
    assert chiral_fields[name]["chiral_correlation"] == 0 and chiral_fields[name]["handedness"] == 0
    assert chiral_cc[name]["improper_operations"] > 0
assert chi == -chi_mirror != 0 and chi_flat == 0
assert abs(avg["monte_carlo_raw"] / avg["closed_form"] - 1) < 0.02 and abs(avg["monte_carlo"] / avg["closed_form"] - 1) < 0.02
assert np.allclose(contrast[+1], -np.sin(phis), atol=1e-12) and np.allclose(contrast[-1], -contrast[+1], atol=1e-12)
assert abs(report["percent"] - 100) < 1e-9 and quadrature["percent"] < 1e-9 and report["percent"] > 100 * (50 * cd_g)
g_field, g_mirror = sig["chiral field"]["dissymmetry"], sig["its mirror image (y -> -y)"]["dissymmetry"]
assert abs(g_field + g_mirror) < 1e-12 and abs(g_field) > 1
assert np.isclose(forbidden_amplitude(d1, d2, d3, enantiomeric_excess=0.3), 0.3 * chi / 6)
assert forbidden_amplitude(d1, d2, d3, enantiomeric_excess=0.0) == 0.0
assert abs(chiral_achiral_signal(a, b) - 0.99) < 1e-12 and abs(b / a - 0.0709) < 1e-4
above = np.abs(ee_true) > 5 * excess_floor(b / a)
assert np.all(np.abs(ee_read[above] - ee_true[above]) < 0.025 * np.abs(ee_true[above]))
assert excess_fisher_per_photon(0.5, chiral_ratio=a**2, background_ratio=b**2) > 1e3 * F_cd
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Improper operations in a field's dynamical symmetry group darken channels for achiral and racemic media only; a
#   chiral medium emits there, with an amplitude proportional to its enantiomeric excess and a helicity set by its sign.
# - A chiral field has no improper operation: it distinguishes enantiomers by intensity in allowed channels instead.
#   The synthetic chiral field of Ayuso et al. carries the complex pseudoscalar $h^{(5)} = 2i\varepsilon(1-\varepsilon^2)
#   e_1^4e_2e^{i\varphi}$; its mirror image carries $-h$, and the two-colour phase sets how the enantiosensitive amplitude
#   interferes, up to complete discrimination for matched electric-dipole amplitudes.
# - In the minimal model, the orientation average leaves $\chi/6$ of the molecular pseudoscalar; the forbidden-to-allowed
#   ratio of one spectrum returns the excess down to the background floor, with about a thousand times more information
#   per photon than circular dichroism.
# - Related: which of these chiral channels survive quantum noise in the driver ([9.12](12_noise_and_inversion_symmetry.ipynb));
#   chiral molecules and photoelectron circular dichroism belong to [chapter 10](../10_atoms_and_molecules/README.md).
