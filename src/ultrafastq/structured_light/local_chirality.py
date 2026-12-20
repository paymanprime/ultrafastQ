# SPDX-License-Identifier: MIT
"""Enantiosensitive response in locally chiral light, with the molecular response computed rather than imported
(watch-list item ``locally_chiral_quantum``; Ayuso, Neufeld, Ordonez, Decleva, Lerner, Cohen, Ivanov & Smirnova,
'Synthetic chiral light for efficient control of chiral light–matter interaction', Nat. Photon. 13, 866 (2019)).

An enantiosensitive signal is the product of two pseudoscalars: one made from the field and one from the molecule.
:func:`ultrafastq.structured_light.certification.synthetic_chiral_field` builds the field's for the ω–2ω field of the
reference, F(t) = e₁ cos ωt x̂ + εe₁ sin ωt ŷ + e₂ cos(2ωt + φ) ẑ (an elliptical ω in the xy plane and a 2ω component
out of it): the chiral correlation function h⁽⁵⁾ = {F*(2ω)·[F*(ω) × F(ω)]}[F(ω)·F(ω)] = 2iε(1 − ε²)e₁⁴e₂e^{iφ}
(:func:`field_pseudoscalar`), a complex pseudoscalar whose phase the two-colour phase sets.  What the library took on
faith was the molecule's.  Here it is computed from a minimal chiral model — three transition dipoles that do not lie
in a plane —

    χ = d₁ · (d₂ × d₃),

which changes sign under reflection, so the two enantiomers carry ±χ.  Averaging over molecular orientations leaves
exactly χ/6 multiplying the field's pseudoscalar, because the isotropic average of three dipole projections is
⟨(d₁·ê_a)(d₂·ê_b)(d₃·ê_c)⟩ = ε_abc χ/6, and that is the whole enantiosensitive amplitude.

The reference's point follows at once.  Both the chiral and the achiral amplitudes here are electric-dipole, so their
ratio is of order one and the contrast 2r/(1+r²) can reach 100% (a dissymmetry factor g of 2), while ordinary circular dichroism rests on the
magnetic-dipole term, smaller by roughly the molecular size over the wavelength, and reaches only a part in
thousands."""

from __future__ import annotations

import numpy as np


def molecular_pseudoscalar(d1, d2, d3) -> float:
    """χ = d₁·(d₂×d₃): non-zero only when the three transition dipoles are not coplanar."""
    return float(np.dot(np.asarray(d1, float), np.cross(np.asarray(d2, float), np.asarray(d3, float))))


def mirror_image(d) -> np.ndarray:
    """Reflection through the xy plane, which turns a molecule into its enantiomer."""
    v = np.array(np.asarray(d, float), copy=True)
    v[2] *= -1
    return v


def rotational_average(d1, d2, d3, *, n_samples: int = 0, seed: int = 0) -> dict:
    """The isotropic average of the three dipole projections onto orthogonal axes, χ/6 in closed form and, when
    ``n_samples`` is given, by sampling random orientations: ``monte_carlo_raw`` averages (d₁·x̂)(d₂·ŷ)(d₃·ẑ) and
    ``monte_carlo`` its antisymmetrized form [(d₁·x̂)(d₂·ŷ)(d₃·ẑ) − (d₁·x̂)(d₂·ẑ)(d₃·ŷ)]/2; both estimate χ/6."""
    chi = molecular_pseudoscalar(d1, d2, d3)
    out = {"closed_form": chi / 6.0, "pseudoscalar": chi}
    if n_samples:
        from scipy.spatial.transform import Rotation
        rot = Rotation.random(int(n_samples), random_state=int(seed))
        a = rot.apply(np.asarray(d1, float))
        b = rot.apply(np.asarray(d2, float))
        c = rot.apply(np.asarray(d3, float))
        out["monte_carlo"] = float(np.mean(a[:, 0] * b[:, 1] * c[:, 2] - a[:, 0] * b[:, 2] * c[:, 1]) / 2)
        out["monte_carlo_raw"] = float(np.mean(a[:, 0] * b[:, 1] * c[:, 2]))
    return out


def enantiosensitive_amplitude(chi: float, field_pseudoscalar, *, coupling: float = 1.0):
    """The enantiosensitive part of the emission amplitude: (χ/6)·h, times whatever coupling the process carries
    (complex when h is, as the h⁽⁵⁾ of :func:`field_pseudoscalar` is)."""
    v = complex(coupling) * float(chi) / 6.0 * complex(field_pseudoscalar)
    return v if (np.iscomplexobj(field_pseudoscalar) or np.iscomplexobj(coupling)) else float(v.real)


def dissymmetry(achiral_amplitude, chiral_amplitude) -> dict:
    """g = 2(I₊ − I₋)/(I₊ + I₋) with I± = |a ± c|²: the chiral amplitude c adds with opposite signs in the two
    enantiomers. For amplitudes in phase g = 4r/(1 + r²) (r = |c/a|); amplitudes in quadrature do not interfere (g = 0).
    Complex amplitudes are accepted; for real ones the result is unchanged."""
    a, c = complex(achiral_amplitude), complex(chiral_amplitude)
    ip, im = abs(a + c) ** 2, abs(a - c) ** 2
    g = 2 * (ip - im) / (ip + im) if (ip + im) > 0 else 0.0
    r = abs(c / a) if a != 0 else np.inf
    contrast = (ip - im) / (ip + im) if (ip + im) > 0 else 0.0
    return {"g": float(g), "contrast": float(contrast), "percent": float(100 * abs(contrast)), "ratio": float(r),
            "intensity_plus": float(ip), "intensity_minus": float(im)}


def magnetic_dipole_dissymmetry(wavelength_nm: float = 800.0, molecule_nm: float = 0.5, *,
                                alignment: float = 1.0) -> dict:
    """The dissymmetry ordinary circular dichroism can reach: the magnetic-dipole amplitude is smaller than the
    electric one by about 2π a/λ, so g ≈ 4·(2π a/λ)·alignment."""
    r = 2 * np.pi * float(molecule_nm) / float(wavelength_nm) * float(alignment)
    return {"ratio": float(r), "g": float(4 * r / (1 + r**2))}


_ELLIPTICITY_MAX_CHIRALITY = 1.0 / np.sqrt(3.0)     # the ω ellipticity that maximizes |h⁽⁵⁾| at a fixed e₁


def _synthetic_field_vectors(e1: float, e2: float, phase: float, ellipticity: float) -> tuple:
    """Fourier vectors F_m (F(t) = Re Σ_m F_m e^{−imωt}) of e₁ cos ωt x̂ + εe₁ sin ωt ŷ + e₂ cos(2ωt + φ) ẑ."""
    f1 = float(e1) * np.array([1.0, 1j * float(ellipticity), 0.0])
    f2 = float(e2) * np.exp(-1j * float(phase)) * np.array([0.0, 0.0, 1.0])
    return f1, f2


def _h5(f1, f2) -> complex:
    """h⁽⁵⁾ = {F*(2ω)·[F*(ω) × F(ω)]}[F(ω)·F(ω)], the chiral correlation function of Ayuso et al. (2019)."""
    f1, f2 = np.asarray(f1, complex), np.asarray(f2, complex)
    return complex(np.dot(np.conj(f2), np.cross(np.conj(f1), f1)) * np.dot(f1, f1))


def field_pseudoscalar(e1: float, e2: float, phase: float, *, ellipticity: float = _ELLIPTICITY_MAX_CHIRALITY) -> complex:
    """The chiral correlation function of the synthetic chiral (model) field of Ayuso et al. (Nat. Photon. 13, 866
    (2019)), F(t) = e₁ cos ωt x̂ + εe₁ sin ωt ŷ + e₂ cos(2ωt + φ) ẑ:

        h⁽⁵⁾ = {F*(2ω)·[F*(ω) × F(ω)]}[F(ω)·F(ω)] = 2iε(1 − ε²) e₁⁴ e₂ e^{iφ}

    in the library's convention F(t) = Re Σ_m F_m e^{−imωt}. It is a complex pseudoscalar: the two-colour phase φ turns
    its phase, not its size, and the mirror image (ε → −ε, or φ → φ + π) carries −h. It vanishes for a single colour (e₂
    = 0), for a linear ω (ε = 0: the field lies in the xz plane, a mirror plane) and for a circular ω (ε = ±1). The
    default ε = 1/√3 maximizes |h| at a fixed e₁."""
    return _h5(*_synthetic_field_vectors(e1, e2, phase, ellipticity))


def enantiosensitive_report(d1, d2, d3, *, e1: float = 1.0, e2: float = 1.0, phase: float = np.pi / 2,
                            achiral_amplitude: float = 1.0, coupling: float = 1.0,
                            ellipticity: float = _ELLIPTICITY_MAX_CHIRALITY) -> dict:
    """Everything together: the molecular pseudoscalar, the field's (the complex h⁽⁵⁾ of :func:`field_pseudoscalar`),
    the enantiosensitive amplitude and the dissymmetry, for a molecule and a synthetic chiral field.  The achiral and
    chiral amplitudes interfere fully when h is real, as at the default φ = π/2 (h = −2ε(1 − ε²)e₁⁴e₂)."""
    chi = molecular_pseudoscalar(d1, d2, d3)
    h = field_pseudoscalar(e1, e2, phase, ellipticity=ellipticity)
    amp = enantiosensitive_amplitude(chi, h, coupling=coupling)
    out = dissymmetry(achiral_amplitude, amp)
    out.update({"chi": chi, "field_pseudoscalar": h, "chiral_amplitude": amp})
    return out


__all__ = ["dissymmetry", "enantiosensitive_amplitude", "enantiosensitive_report", "field_pseudoscalar",
           "magnetic_dipole_dissymmetry", "mirror_image", "molecular_pseudoscalar", "rotational_average"]
