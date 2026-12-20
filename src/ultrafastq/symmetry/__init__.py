# SPDX-License-Identifier: MIT
"""Dynamical symmetry of a driving field and the harmonic selection rules it implies (level 1).

The field's components (harmonic index m of the fundamental, helicity σ ∈
{+1, −1, 0 for linear}) define a dynamical symmetry: a rotation by θ about the
propagation axis combined with a time shift τ leaves the field invariant when
σθ + mωτ ∈ 2πℤ for every circular part (σ, m) of every component (a linear
colour has both circular parts, σ = ±1).  An in-plane harmonic of helicity s at
order q is allowed when sθ + qωτ ∈ 2πℤ for every such (θ, τ), which holds
exactly when (s, q) is an integer combination of the components' (σ, m) (and of
(N_c, 0) for a crystal of rotational order N_c): the photon-number lattice of
the drive.  The allowed harmonic orders and helicities follow from that lattice
alone, with no lookup table; the channel rule of
`structured_light.bicircular_allowed_harmonics` is reproduced as a test of the
engine, `chiral_qhhg.circular_quantum_lines` and
`chiral_qhhg.bicircular_quantum_lines` take the lines that fluctuations open
from it, and `dynamical_symmetry_group` (three-dimensional fields, improper
operations) gives the same orders for planar fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Optional, Sequence


@dataclass(frozen=True)
class FieldComponent:
    harmonic: int          # m: frequency m ω
    helicity: int          # +1, -1, or 0 (linear, along x)
    amplitude: complex = 1.0   # of the unit vector (x̂ + iσŷ)/√2 for σ = ±1, of x̂ for σ = 0, in E = Re Σ a ê e^{−imωt}


def _egcd(a: int, b: int) -> tuple:
    """(g, x, y) with a x + b y = g = gcd(a, b) ≥ 0."""
    sa, sb = (1 if a >= 0 else -1), (1 if b >= 0 else -1)
    a, b = abs(a), abs(b)
    x0, y0, x1, y1 = 1, 0, 0, 1
    while b:
        k = a // b
        a, b = b, a - k * b
        x0, x1 = x1, x0 - k * x1
        y0, y1 = y1, y0 - k * y1
    return a, sa * x0, sb * y0


def _lattice_basis(generators) -> tuple:
    """(g, c, d) of the integer lattice spanned by the (s, q) generators: it is {(s, q): g | q and s ≡ c q/g (mod d)}
    (s = c q/g when d = 0), with g the gcd of the q's and d ≥ 0 the generator of its intersection with q = 0."""
    vs = [(int(s), int(q)) for s, q in generators]
    g, w = 0, []
    for _, q in vs:                     # Bezout coefficients: sum_j w_j q_j = g
        g2, x, y = _egcd(g, q)
        w = [x * wi for wi in w] + [y]
        g = g2
    if g == 0:
        d = 0
        for s, _ in vs:
            d = gcd(d, s)
        return 0, 0, d
    c = sum(wi * s for wi, (s, _) in zip(w, vs))
    d = 0
    for s, q in vs:
        d = gcd(d, s - (q // g) * c)
    return g, (c % d if d else c), d


def _in_lattice(basis: tuple, s: int, q: int) -> bool:
    g, c, d = basis
    if g == 0:
        return q == 0 and (s % d == 0 if d else s == 0)
    if q % g:
        return False
    r = s - c * (q // g)
    return r % d == 0 if d else r == 0


@dataclass(frozen=True)
class FieldSymmetry:
    order: Optional[int]          # N of the rotational dynamical symmetry C_N (1: none beyond the identity; None: C_∞)
    kind: str                     # "bicircular" | "linear" | "circular" | "elliptical" | "crystal" | "rotational" | "none"
    crystal_order: Optional[int] = None
    note: str = ""
    lattice: Optional[tuple] = None      # generators (s, q) of the photon-number lattice
    linear_emission: bool = False        # orders with both helicities are linearly polarized (a mirror symmetry)

    def _generators(self) -> tuple:
        if self.lattice is not None:
            return self.lattice
        # a FieldSymmetry built by hand: the lattice its kind and order describe
        if self.kind == "circular":
            return ((1, 1),)
        if self.kind == "linear":
            return ((1, 1), (-1, 1))
        if self.kind == "none" or self.order is None or int(self.order) <= 1:
            return ((1, 0), (0, 1))
        return ((1, 1), (int(self.order), 0))

    def period_divisor(self) -> int:
        """g: the field repeats after T/g (T the fundamental period), so only multiples of g are emitted."""
        return _lattice_basis(self._generators())[0]

    def allows(self, helicity: int, q: int) -> bool:
        """Whether the symmetry allows an in-plane harmonic of helicity ±1 at order q."""
        return _in_lattice(_lattice_basis(self._generators()), int(helicity), int(q))

    def allowed_orders(self, n_max: int) -> dict:
        """{order: helicity} of the harmonics the symmetry allows in the dipole approximation (in-plane emission): +1 or
        −1 when one helicity alone is allowed (circular), 0 when both are and a mirror symmetry of the field makes the
        harmonic linearly polarized, None when both are and no symmetry fixes their ratio (elliptical in general)."""
        basis = _lattice_basis(self._generators())
        both = 0 if (self.linear_emission or (self.lattice is None and self.kind == "linear")) else None
        out = {}
        for q in range(1, int(n_max) + 1):
            p, m = _in_lattice(basis, 1, q), _in_lattice(basis, -1, q)
            if p and m:
                out[q] = both
            elif p:
                out[q] = +1
            elif m:
                out[q] = -1
        return out

    def forbidden(self, n_max: int) -> tuple:
        allowed = self.allowed_orders(n_max)
        return tuple(q for q in range(1, n_max + 1) if q not in allowed)


def _circular_parts(comps) -> dict:
    """{harmonic: (A₊, A₋)}: the complex amplitudes of the two circular parts of each colour, in
    E = Re Σ_m (A₊ ê₊ + A₋ ê₋) e^{−imωt} with ê_σ = (x̂ + iσŷ)/√2; a linear part (helicity 0) lies along x."""
    parts: dict = {}
    for c in comps:
        ap, am = parts.get(int(c.harmonic), (0j, 0j))
        a = complex(c.amplitude)
        if c.helicity == 0:
            ap, am = ap + a / 2**0.5, am + a / 2**0.5
        elif c.helicity > 0:
            ap += a
        else:
            am += a
        parts[int(c.harmonic)] = (ap, am)
    return parts


def _mirror_symmetric(comps) -> bool:
    """Whether a reflection about an in-plane axis, alone or with a time shift, leaves the field invariant, so that an
    order with both helicities is emitted linearly polarized.

    Every colour must be linearly polarized (circular parts of equal magnitude), along an axis at the angle
    −½ arg(A₊A₋*) (modulo π).  Colours along one axis keep the reflection about it.  Colours along two perpendicular
    axes keep a reflection with the time shift T/(2g) (g the common factor of the harmonics) when m/g is even for
    every colour along one axis and odd for every colour along the other, as for ω along x with 2ω along y; ω along
    x with 3ω along y, or two colours at 45°, keep none."""
    parts = _circular_parts(comps)
    axes = {}
    for m, (ap, am) in parts.items():
        if abs(abs(ap) - abs(am)) > 1e-9 * max(abs(ap), abs(am), 1e-300) or abs(ap) == 0.0:
            return False                                   # a circular or elliptical colour
        u = ap * am.conjugate()
        axes[m] = u / abs(u)                               # e^{−2iθ}: θ the angle of the colour's axis
    ms = sorted(axes)
    ref = axes[ms[0]]
    along = [m for m in ms if abs(axes[m] - ref) < 1e-7]
    across = [m for m in ms if abs(axes[m] + ref) < 1e-7]
    if len(along) + len(across) < len(ms):
        return False                                       # an axis neither parallel nor perpendicular to the first
    if not across:
        return True
    g = 0
    for m in ms:
        g = gcd(g, m)
    even = lambda group: all((m // g) % 2 == 0 for m in group)          # noqa: E731
    odd = lambda group: all((m // g) % 2 == 1 for m in group)           # noqa: E731
    return (even(along) and odd(across)) or (even(across) and odd(along))


def symmetry_from_field(components: Sequence[FieldComponent], *, crystal_order: Optional[int] = None) -> FieldSymmetry:
    """Derive the dynamical symmetry of a superposition of circularly (or linearly) polarized colours.

    Each circular colour (m, σ = ±1) contributes the vector (σ, m) to the photon-number lattice, each linear colour
    both (+1, m) and (−1, m), and a crystal of rotational order N_c the vector (N_c, 0); an in-plane harmonic (s, q) is
    allowed when it lies in the lattice.  Two counter-rotating coprime colours ω (σ = +1) and rω (σ = −1) give C_{r+1}:
    q = k(r + 1) ± 1 with alternating helicity.  A common factor g of the harmonics, as in (2ω, 4ω), adds the time
    translation T/g: only multiples of g are emitted (2, 4, 8, 10, ... for (2ω, 4ω)).  Co-rotating colours m₁ω and m₂ω
    keep C_{|m₂ − m₁|/g}: none for ω + 2ω (every order, both helicities), C_2 for ω + 3ω (odd orders, both
    helicities).  Linear colours keep the half-cycle symmetry (odd orders only) only if all their harmonics are odd:
    ω + 2ω gives every order.  A single circular colour has C_∞ (no harmonics); in a crystal of order N_c it has
    C_{N_c}.  A linear colour given with helicity 0 lies along x; one given as its two circular parts, (m, +1) with
    amplitude A₊ and (m, −1) with A₋ of the same magnitude (amplitudes of (x̂ ± iŷ)/√2 in E = Re Σ a ê e^{−imωt}), lies
    at the angle −½ arg(A₊A₋*): along x for equal amplitudes, along y for opposite ones.  Orders with both helicities
    are reported linearly polarized (helicity 0) when the field keeps a reflection about an in-plane axis, alone or
    with a time shift: linear colours along one axis, or along two perpendicular axes as ω (x) + 2ω (y), which keeps
    the reflection with the half-period shift.  Without one, as for ω (x) + 3ω (y), for linear colours at another angle
    and for elliptical colours, they are reported as None (elliptical in general);
    :func:`dynamical_symmetry_group` gives the polarization of each order from the polarization vectors.
    """
    comps = [c for c in components if c.amplitude != 0.0]
    if not comps:
        raise ValueError("no field components")
    gens = []
    for c in comps:
        s, m = c.helicity, c.harmonic
        if s not in (-1, 0, 1) or int(m) != m:
            raise ValueError(f"a component needs an integer harmonic and helicity +1, -1 or 0 (linear): {c!r}")
        gens += [(1, int(m)), (-1, int(m))] if s == 0 else [(int(s), int(m))]
    if crystal_order is not None:
        if int(crystal_order) != crystal_order or int(crystal_order) < 1:
            raise ValueError(f"crystal_order must be a positive integer, got {crystal_order!r}")
        gens.append((int(crystal_order), 0))
    g, _, d = _lattice_basis(gens)
    order = d if d else None
    parts = _circular_parts(comps)
    circular = all((ap == 0) != (am == 0) for ap, am in parts.values())          # every colour one circular part
    both = any(ap != 0 for ap, _ in parts.values()) and any(am != 0 for _, am in parts.values())
    mirror = crystal_order is None and _mirror_symmetric(comps)
    if crystal_order is not None:
        kind = "crystal"
    elif order is None:
        kind = "circular"
    elif mirror:
        kind = "linear"
    elif len(parts) == 1:
        kind = "elliptical"
    elif order == 1:
        kind = "none"
    elif circular and both:
        kind = "bicircular"
    else:
        kind = "rotational"
    sym = FieldSymmetry(order, kind, None if crystal_order is None else int(crystal_order), "", tuple(gens), mirror)
    rot = "continuous rotation symmetry C_inf" if order is None else ("no rotational dynamical symmetry" if order == 1
                                                                        else f"dynamical symmetry C_{order}")
    shift = f" and the time translation T/{g}" if g > 1 else ""
    first = sorted(sym.allowed_orders(max(12, 4 * g * (order or 1))))[:6]
    return FieldSymmetry(sym.order, sym.kind, sym.crystal_order, f"{kind}: {rot}{shift}; allowed orders {first}...",
                         sym.lattice, sym.linear_emission)


def selection_rules(field_symmetry: FieldSymmetry, n_max: int) -> dict:
    allowed = field_symmetry.allowed_orders(n_max)
    return {"allowed": sorted(allowed), "helicity": allowed, "forbidden": list(field_symmetry.forbidden(n_max)),
            "symmetry": field_symmetry.kind, "order": field_symmetry.order, "period_divisor": field_symmetry.period_divisor()}


def breaking_witness(field_symmetry: FieldSymmetry, yields: dict, *, n_max: Optional[int] = None) -> dict:
    """Fraction of the harmonic yield in symmetry-forbidden orders: zero for an exactly symmetric drive."""
    n_max = n_max or max(yields)
    forbidden = set(field_symmetry.forbidden(n_max))
    total = sum(float(v) for v in yields.values())
    bad = sum(float(v) for q, v in yields.items() if q in forbidden)
    return {"forbidden_fraction": bad / total if total > 0 else 0.0, "forbidden_orders": sorted(forbidden & set(yields))}


from .improper import channel_dimension, chiral_channels, dynamical_symmetry_group  # noqa: E402

__all__ = ["FieldComponent", "FieldSymmetry", "symmetry_from_field", "selection_rules", "breaking_witness",
           "channel_dimension", "chiral_channels", "dynamical_symmetry_group"]
