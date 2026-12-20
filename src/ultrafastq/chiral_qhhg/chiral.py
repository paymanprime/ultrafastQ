# SPDX-License-Identifier: MIT
"""Chiral / bicircular quantum-light HHG and polarization observables.

Fluctuation-induced symmetry breaking: nonclassical structured drivers
open harmonic channels that are CLASSICALLY FORBIDDEN by polarization
selection rules. Anchors: Rivera-Dean, Stammer, Ciappina & Lewenstein,
"Structured Squeezed Light Allows for High-Harmonic Generation in
Classically Forbidden Geometries", PRL 135, 013801 (2025) —
PEER-REVIEWED; bicircular extension after Stammer, Granados &
Rivera-Dean, arXiv:2603.24377 (2026) — PREPRINT, flagged.

The picture (the library's standard Husimi-ensemble machinery,
generalized to TWO polarization modes σ₊/σ₋): each shot draws a Jones
vector (E₊, E₋); the semiclassical single-shot yield follows the
ellipticity response ``Y^cl(e) = I^p exp(−e²/Δε²)`` (recollision
suppressed toward circularity, e = (I₊−I₋)/(I₊+I₋)); the quantum yield
is the ensemble average ``Y_q = ⟨Y^cl(e(E₊, E₋))⟩``.

* A bright coherent CIRCULAR driver has e = 1 shot by shot → the
  exponentially suppressed classical floor exp(−1/Δε²): forbidden.
* Vacuum/squeezed fluctuations in the ORTHOGONAL polarization pull
  per-shot |e| below 1 → the yield ACTIVATES, growing with the
  orthogonal squeezing r and fading toward the classical floor as the
  driver brightens (δ ~ √((sinh²r+½)/n̄) — fluctuations are relative).
* Bicircular (ω, 2ω counter-rotating): the classical 3n±1 rules (see
  :mod:`ultrafastq.structured_light`) leak into the forbidden 3n lines
  with intensity ∝ the VARIANCE of the field-asymmetry parameter — a
  fluctuation-induced (mean-free) breaking of the three-fold dynamical
  symmetry; helicity alternation of the allowed lines survives.

Caveats: the ellipticity-response width Δε is a semiclassical INPUT
(gas/intensity dependent), exposed as a parameter; forbidden-geometry
yields are exponential activations, so the honest observables are
scalings and on/off contrasts, not absolute rates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# the two-polarization Husimi ensemble
# ---------------------------------------------------------------------------

def _husimi_samples(alpha: complex, r: float, phi: float, n: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Husimi samples of a displaced squeezed mode IN α UNITS
    (consistent with the displacement): per-axis Husimi variance
    (e^{∓2r}+1)/4 — vacuum gives Var(Re α) = Var(Im α) = 1/2, total
    complex variance 1 (the Q-function of vacuum)."""
    sx = np.sqrt(0.25 * (np.exp(-2 * r) + 1.0))
    sy = np.sqrt(0.25 * (np.exp(+2 * r) + 1.0))
    x = rng.normal(0.0, sx, n)
    y = rng.normal(0.0, sy, n)
    c, s = np.cos(phi), np.sin(phi)
    return complex(alpha) + (x * c - y * s) + 1j * (x * s + y * c)


def polarization_husimi_ensemble(
    alpha_plus: complex,
    alpha_minus: complex = 0.0,
    r_plus: float = 0.0,
    r_minus: float = 0.0,
    phi_plus: float = 0.0,
    phi_minus: float = 0.0,
    n_samples: int = 60000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Sample the σ₊/σ₋ driver's joint Husimi distribution.

    Returns the per-shot Jones components, intensities, the signed
    circular ellipticity ``e = (I₊−I₋)/(I₊+I₋)`` (|e| = 1 circular,
    0 linear) and total intensity.
    """
    rng = rng or np.random.default_rng(0)
    Ep = _husimi_samples(alpha_plus, r_plus, phi_plus, n_samples, rng)
    Em = _husimi_samples(alpha_minus, r_minus, phi_minus, n_samples,
                         rng)
    Ip, Im = np.abs(Ep) ** 2, np.abs(Em) ** 2
    return {
        "E_plus": Ep, "E_minus": Em,
        "I_plus": Ip, "I_minus": Im,
        "I_total": Ip + Im,
        "ellipticity": (Ip - Im) / (Ip + Im),
    }


# ---------------------------------------------------------------------------
# the classically forbidden geometry
# ---------------------------------------------------------------------------

def forbidden_geometry_yield(
    n_bar: float,
    r_orth: float = 0.0,
    ellipticity_width: float = 0.3,
    order_p: int = 3,
    n_samples: int = 60000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Harmonic yield of a circular driver + fluctuating orthogonal mode.

    Driver: bright coherent σ₊ (⟨n⟩ = n_bar) + squeezed-vacuum σ₋
    (squeezing r_orth). Single-shot yield ``I_tot^p exp(−e²/Δε²)``;
    the CLASSICAL reference is the shot-by-shot-circular floor
    ``n_bar^p exp(−1/Δε²)``. Enhancement = quantum/classical: → 1 as
    n̄ → ∞ (fluctuations are relative), grows with r_orth
    (PRL 135, 013801).
    """
    rng = rng or np.random.default_rng(1)
    ens = polarization_husimi_ensemble(np.sqrt(n_bar), 0.0,
                                       r_minus=r_orth,
                                       n_samples=n_samples, rng=rng)
    w2 = ellipticity_width**2
    Y = float(np.mean(ens["I_total"] ** order_p
                      * np.exp(-ens["ellipticity"] ** 2 / w2)))
    Y_cl = float(n_bar**order_p * np.exp(-1.0 / w2))
    return {
        "yield_quantum": Y,
        "yield_classical_floor": Y_cl,
        "enhancement": Y / Y_cl,
        "log_enhancement": float(np.log(Y / Y_cl)),
        "mean_abs_ellipticity": float(np.mean(np.abs(ens["ellipticity"]))),
        "provenance": "peer-reviewed:PRL-135-013801",
    }


def symmetry_breaking_witness(ensemble: dict) -> dict:
    """Certify the breaking as FLUCTUATION-induced: the orthogonal
    field has (near-)zero MEAN but nonzero VARIANCE — the forbidden
    yield is driven by ⟨|δE|²⟩, not |⟨δE⟩|². Vacuum floor of the
    Husimi variance per complex mode = 1; squeezed mode:
    sinh²r + 1."""
    Em = ensemble["E_minus"]
    mean_b = complex(np.mean(Em))
    var_b = float(np.mean(np.abs(Em - mean_b) ** 2))
    return {
        "mean_breaking": mean_b,
        "var_breaking": var_b,
        "vacuum_floor": 1.0,
        "fluctuation_induced": bool(abs(mean_b) ** 2 < 0.05 * var_b),
    }


# ---------------------------------------------------------------------------
# bicircular quantum leakage
# ---------------------------------------------------------------------------

def asymmetry_variance(n_bar: float, r: float = 0.0) -> float:
    """Relative variance of the field-asymmetry parameter for a bright
    bicircular driver with a squeezed fluctuation mode:
    ``v = (sinh²r + ½)/n̄`` (vacuum floor ½/n̄)."""
    return float((np.sinh(r) ** 2 + 0.5) / n_bar)


def bicircular_quantum_lines(
    q_max: int = 16,
    ratio: int = 2,
    asym_variance: float = 0.0,
    plateau: float = 1.0,
    leak_coeff: float = 1.0,
) -> dict:
    """Bicircular harmonic comb with fluctuation-induced forbidden lines.

    Classical structure from :mod:`ultrafastq.structured_light`
    (allowed q = k(r + 1) ± 1 with alternating helicity for ω–rω,
    3n±1 for ω–2ω); quantum fluctuations of the asymmetry parameter (the
    polarization orthogonal to each colour, σ₋ at ω and σ₊ at rω) leak
    intensity ``leak·v`` into the classically forbidden lines they open at
    first order (forbidden AMPLITUDE ∝ the per-shot asymmetry, mean-free →
    intensity ∝ variance), and dress the allowed lines by (1 + v).
    v = 0 reproduces the classical selection rules EXACTLY.
    (Bicircular quantum treatment: arXiv:2603.24377, PREPRINT.)

    The opened lines follow from the photon-number lattice of
    :func:`ultrafastq.symmetry.symmetry_from_field`: a fluctuation photon
    (σ_f, m_f) absorbed or emitted moves an allowed (s, q) by ±(σ_f, m_f),
    which reaches q ≡ ±3 (mod r + 1), with helicity +1 at q ≡ 3 and −1 at
    q ≡ −3.  For ω–2ω these are the 3n lines (both helicities, reported as
    0); for odd r both colours and their noise are odd harmonics, the field
    keeps its half-period inversion and no even line opens at any order:
    ω–3ω has no forbidden line, its 4n and 4n + 2 orders stay dark.  """
    from ..structured_light import bicircular_allowed_harmonics
    from ..symmetry import FieldComponent, symmetry_from_field

    cl = bicircular_allowed_harmonics(q_max, r=ratio)
    allowed = list(cl["allowed"])
    # helicity is returned as a dict {order: +-1}
    hel = {int(q): int(cl["helicity"][q]) for q in allowed}
    sym = symmetry_from_field([FieldComponent(1, +1), FieldComponent(int(ratio), -1)])
    noise = ((-1, 1), (+1, int(ratio)))          # (helicity, harmonic) of the orthogonal polarization of each colour

    def opened(q):
        """Helicities s with (s, q) one fluctuation photon away from the classical lattice."""
        return {s for s in (+1, -1) for s_f, m_f in noise for sign in (+1, -1) if sym.allows(s - sign * s_f, q - sign * m_f)}

    orders = np.arange(1, q_max + 1)
    intens, helicity, forbidden = [], [], []
    for q in orders:
        if int(q) in allowed:
            intens.append(plateau * (1.0 + asym_variance))
            helicity.append(hel[int(q)])
            forbidden.append(False)
            continue
        hs = opened(int(q))
        if hs:
            intens.append(leak_coeff * asym_variance)
            helicity.append(hs.pop() if len(hs) == 1 else 0)
            forbidden.append(True)
        else:
            intens.append(0.0)
            helicity.append(0)
            forbidden.append(False)
    return {
        "orders": orders,
        "intensity": np.array(intens),
        "helicity": np.array(helicity),
        "forbidden_line": np.array(forbidden),
        "allowed_classical": np.array(allowed),
        "asym_variance": float(asym_variance),
        "provenance": "preprint:arXiv-2603.24377 (bicircular leakage)",
    }


# ---------------------------------------------------------------------------
# Stokes statistics
# ---------------------------------------------------------------------------

def stokes_statistics(
    alpha_plus: complex,
    alpha_minus: complex = 0.0,
    r_plus: float = 0.0,
    r_minus: float = 0.0,
    phi_minus: float = 0.0,
    n_samples: int = 120000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Ensemble Stokes parameters of the two-polarization driver.

    S₀ = I₊+I₋, S₁ = 2Re(E₊*E₋), S₂ = 2Im(E₊*E₋), S₃ = I₊−I₋.
    Anchors: bright coherent σ₊ → ⟨S₃⟩/⟨S₀⟩ → 1; Var S₁ = Var S₂ =
    2n̄ (Husimi shot noise, vacuum σ₋); squeezing σ₋ at phi = 0 skews
    ``Var S₁ / Var S₂ = (e^{−2r}+1)/(e^{2r}+1)``; swapping σ₊ ↔ σ₋
    flips ⟨S₃⟩ exactly (mirror/chirality flip).
    """
    rng = rng or np.random.default_rng(2)
    ens = polarization_husimi_ensemble(alpha_plus, alpha_minus,
                                       r_plus=r_plus, r_minus=r_minus,
                                       phi_minus=phi_minus,
                                       n_samples=n_samples, rng=rng)
    Ep, Em = ens["E_plus"], ens["E_minus"]
    S0 = ens["I_total"]
    S1 = 2.0 * np.real(np.conj(Ep) * Em)
    S2 = 2.0 * np.imag(np.conj(Ep) * Em)
    S3 = ens["I_plus"] - ens["I_minus"]
    out = {}
    for name, S in (("S0", S0), ("S1", S1), ("S2", S2), ("S3", S3)):
        out[f"mean_{name}"] = float(np.mean(S))
        out[f"var_{name}"] = float(np.var(S))
    out["degree_circular"] = out["mean_S3"] / out["mean_S0"]
    return out


#: Rotational order of the classical circular selection rule for the materials of
#: arXiv:2605.28236: a hexagonal lattice allows q = 6n +- 1, a three-fold one q = 3n +- 1.
CIRCULAR_SELECTION_ORDER = {"graphene": 6, "mos2": 3}


def circular_quantum_lines(q_max: int = 16, rotational_order: int = 6, variance: float = 0.0,
                           plateau: float = 1.0, leak_coeff: float = 1.0) -> dict:
    """Harmonic comb of a single-colour circularly polarized driver on a
    crystal of rotational order ``N``, with the lines its fluctuations open.

    A circular field on an ``N``-fold symmetric crystal allows only
    ``q = nN ± 1``, with the helicity of the driver for ``q = nN + 1`` and
    the opposite one for ``q = nN − 1`` (for ``N = 2`` the two families
    coincide: every odd order, with both helicities, reported as 0).
    Quantum fluctuations of the driving field break its dynamical symmetry
    while leaving the crystal symmetry untouched (Stammer, Rivera-Dean, Kim,
    Chacón, Gao, Granados, arXiv:2605.28236, preprint).  There the breaking
    term is the anomalous correlation ⟨a_R a_L⟩ of the two circular modes, a
    pair of photons of zero net helicity (the helicity-zero channel), and
    the harmonics it opens are ``q = 3j``: 3 and 9 in graphene, whose
    spectrum keeps only odd orders because the crystal's inversion symmetry
    is intact, and 3, 6, 9 in MoS2.

    The opened lines follow from the photon-number lattice of
    :func:`ultrafastq.symmetry.symmetry_from_field`, generated by the
    driver's photon (σ, m) = (+1, 1) and the crystal's (N, 0): one photon of
    the orthogonal circular polarization, (−1, 1), absorbed or emitted (the
    pair of the reference less one photon of the driver) moves an allowed
    (s, q) to ``q ≡ 3 (mod N)`` with helicity +1 and to ``q ≡ −3 (mod N)``
    with helicity −1.  Those of these orders that the classical rule forbids
    carry the intensity ``leak_coeff·variance``: ``6n + 3`` for ``N = 6`` and
    ``3n`` for ``N = 3`` (both helicities, reported as 0), ``5n + 3`` and
    ``5n + 2`` for ``N = 5``.  The orders ``6n``, and every even order of a
    crystal of even ``N``, stay dark at every order of the fluctuation: a
    single-colour field changes sign after half a period and such a crystal
    is symmetric under the rotation by π.  ``opened_line`` marks the opened
    orders (``helicity_zero_line`` is the same mask under the name of the
    channel that opens them).

    ``variance = 0`` reproduces the classical selection rule exactly."""
    from ..symmetry import FieldComponent, symmetry_from_field

    N = int(rotational_order)
    if N < 2:
        raise ValueError("the rotational order must be at least two")
    v = float(variance)
    if v < 0:
        raise ValueError("the variance must be non-negative")
    sym = symmetry_from_field([FieldComponent(1, +1)], crystal_order=N)
    s_f, m_f = -1, 1                      # (helicity, harmonic) of the polarization orthogonal to the driver

    def reached(q):
        """Helicities s with (s, q) one fluctuation photon away from the classical lattice."""
        return {s for s in (+1, -1) for sign in (+1, -1) if sym.allows(s - sign * s_f, q - sign * m_f)}

    q = np.arange(1, int(q_max) + 1)
    allowed, opened, helicity = [], [], []
    for order in q:
        classical = {s for s in (+1, -1) if sym.allows(s, int(order))}
        hs = classical or reached(int(order))
        allowed.append(bool(classical))
        opened.append(bool(hs) and not classical)
        helicity.append(next(iter(hs)) if len(hs) == 1 else 0)
    allowed, opened, helicity = np.array(allowed, bool), np.array(opened, bool), np.array(helicity, int)
    intensity = np.where(allowed, float(plateau) * (1.0 + v), 0.0) + np.where(opened, float(leak_coeff) * v, 0.0)
    return {"orders": q, "intensity": intensity, "helicity": helicity, "allowed": allowed,
            "opened_line": opened, "helicity_zero_line": opened, "forbidden_line": ~allowed,
            "allowed_classical": q[allowed], "opened_orders": q[opened], "rotational_order": N, "variance": v,
            "activated_intensity": float(np.sum(intensity[opened])),
            "classical_limit_dark": bool(v == 0.0 and np.all(intensity[~allowed] == 0.0)),
            "provenance": "preprint:arXiv-2605.28236 (circular quantum light, helicity-zero channel)",
            "scope": ("selection-rule level model of a single-colour circular driver: the crystal symmetry is untouched "
                      "and only the dynamical symmetry of the field is broken, so the activated intensity is linear in "
                      "the field-fluctuation variance at leading order; no microscopic band structure")}
