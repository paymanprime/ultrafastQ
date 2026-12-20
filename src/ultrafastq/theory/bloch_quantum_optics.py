# SPDX-License-Identifier: MIT
"""Nonclassical light after high-harmonic generation in semiconductors, in a Bloch-based description
(Rivera-Dean, Stammer, Maxwell, Lamprou, Ordóñez, Pisanty, Tzallas, Lewenstein & Ciappina,
Phys. Rev. B 109, 035203 (2024); arXiv:2309.14435 — distinct from the same authors' Wannier–Bloch treatment,
arXiv:2211.00033).

The solid is a two-band tight-binding model of wurtzite ZnO, driven along Γ–M (x) or Γ–A (z) by a linearly polarized
mid-infrared pulse.  In the frame of the canonical crystal momentum K (k = K + A(t)) the semiconductor Bloch
equations for each K read

    dπ/dt = −[i ε_g(k) + 1/T₂] π − i E(t) d(k) w,      dn_c/dt = −2 E(t) d(k) Im π,      w = 1 − 2 n_c,

with the band gap ε_g = E_c − E_v and the k·p transition dipole d(k) = √(E_p / [2 ε_g(k)²]).  The dephasing time T₂
enters only the coherence.  Two quantities of the solution drive the light (paper Eqs. B19–B20):

    M_ter(t) = Σ_K d(k) (π + π*)              (interband polarization)
    M_tra(t) = Σ_K Σ_m n_m ∂E_m/∂k           (intraband velocity of the carriers)

and in the quantum-optical treatment every field mode q is displaced by (paper Eq. 28, summed over the zone)

    χ̄_q = κ_q ∫ dτ [ −M_ter(τ) f_q(τ) + M_tra(τ) F_q(τ) ],      f_q = f(τ) e^{iω_q τ},  F_q = ∫^τ f_q,

where f is the pulse envelope that weights the mode functions and κ_q = N_z g(ω_q)/ħ ∝ √q collects the number of
Brillouin zones driven and the single-photon field.  κ₁ is not fixed by the paper's text (the quantization volume is
not given), so it is a parameter here, with :func:`calibrate_coupling` to set it from a target displacement.

Conditioning on HHG — the projector 1 − ⊗|0_q⟩⟨0_q| (paper Eq. 34) — leaves the multimode entangled state
⊗|χ̄_q⟩ − ξ ⊗|0_q⟩ (Eq. 35) and, after projecting the harmonics on their coherent states, the fundamental in the
superposition |χ̄₁⟩ − ξ_IR |ξ_UV|² |0⟩ (Eq. 36).  With x = |χ̄₁|² and ξ_UV → 1 its fidelities are closed forms,

    F(|χ̄₁⟩) = 1 − e^{−x},        F(|1⟩) = x e^{−x} / (1 − e^{−x}),

so a small displacement gives a displaced single photon (the "kitten", Wigner-negative) and a large one a coherent
state.  The linear entropy of each mode in Eq. 35 follows in closed form from the coherent overlaps.

Two remarks on the paper's inputs, kept visible.  (i) The Kane parameters are quoted as E_p,x = E_p,y = 0.355 a.u.
and E_p,z = 0.479 a.u. in the text but in the transposed order in its Table I; the text's assignment is used, since
the two in-plane directions of wurtzite are equivalent.  (ii) The paper integrates electrons near Γ; here the full
zone along the field is integrated, where a filled valence band carries no current, so the intraband term comes from
the excited carriers alone, and transverse momenta can be sampled explicitly (:func:`transverse_gap_offsets`).  The
k⊥ = 0 cut has the smallest gap along the whole path: there the populations saturate towards one half above about
0.3 V/Å through repeated Landau–Zener passages, the carrier current averages away, and the fundamental's
displacement falls instead of growing; averaging over transverse momenta raises the gap for most electrons and
restores the growth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

AU_FIELD_V_PER_A = 51.422067476            # 1 a.u. of field in V/Å
AU_TIME_FS = 0.02418884326585747           # 1 a.u. of time in fs
EV_PER_HARTREE = 27.211386245988


# ------------------------------------------------------------------ ZnO two-band model (paper Table I)

ZNO_COEFFS = {
    "x": {"v": [-0.0928, 0.0705, 0.0200, -0.0012, 0.0029, 0.0006],
          "c": [0.0898, -0.0814, -0.0024, -0.0048, -0.0003, -0.0009], "a": 5.32, "Ep": 0.355},
    "y": {"v": [-0.0307, 0.0307], "c": [0.1147, -0.1147], "a": 6.14, "Ep": 0.355},
    "z": {"v": [-0.0059, 0.0059], "c": [0.0435, -0.0435], "a": 9.83, "Ep": 0.479},
}
ZNO_GAP = 3.3 / EV_PER_HARTREE             # band gap at Γ


@dataclass(frozen=True)
class TightBindingBands:
    """Two bands E_v(k) = Σ_j α_v^j cos(j k a) and E_c(k) = E_g + Σ_j α_c^j cos(j k a) along one crystal direction,
    with the k·p dipole d(k) = √(E_p / [2 ε_g(k)²])."""
    alpha_v: tuple
    alpha_c: tuple
    lattice: float
    kane: float
    gap: float = ZNO_GAP
    name: str = ""

    def energies(self, k: np.ndarray) -> tuple:
        k = np.asarray(k, float)
        ev = sum(a * np.cos(j * k * self.lattice) for j, a in enumerate(self.alpha_v))
        ec = self.gap + sum(a * np.cos(j * k * self.lattice) for j, a in enumerate(self.alpha_c))
        return ev, ec

    def velocities(self, k: np.ndarray) -> tuple:
        k = np.asarray(k, float)
        vv = sum(-a * j * self.lattice * np.sin(j * k * self.lattice) for j, a in enumerate(self.alpha_v))
        vc = sum(-a * j * self.lattice * np.sin(j * k * self.lattice) for j, a in enumerate(self.alpha_c))
        return vv, vc

    def band_gap(self, k: np.ndarray) -> np.ndarray:
        ev, ec = self.energies(k)
        return ec - ev

    def dipole(self, k: np.ndarray) -> np.ndarray:
        return np.sqrt(self.kane / (2.0 * self.band_gap(k) ** 2))

    @property
    def zone(self) -> float:
        return float(np.pi / self.lattice)

    def gap_range(self, n: int = 2001) -> tuple:
        k = np.linspace(-self.zone, self.zone, n)
        g = self.band_gap(k)
        return float(g.min()), float(g.max())


def zno_bands(direction: str = "x") -> TightBindingBands:
    """ZnO along Γ–M (``"x"``), Γ–K (``"y"``) or Γ–A (``"z"``), from the paper's Table I."""
    c = ZNO_COEFFS[str(direction)]
    return TightBindingBands(tuple(c["v"]), tuple(c["c"]), c["a"], c["Ep"], ZNO_GAP, name=f"ZnO {direction}")


# ------------------------------------------------------------------ the driving pulse

@dataclass(frozen=True)
class MidInfraredPulse:
    """Linearly polarized pulse E(t) = E₀ f(t) cos(ω t) with a Gaussian envelope f of the given intensity FWHM;
    defaults are the paper's: λ = 3.25 µm, 9 optical cycles (~96 fs)."""
    field_v_per_a: float = 0.5
    wavelength_um: float = 3.25
    fwhm_cycles: float = 9.0
    span_fwhm: float = 1.8

    @property
    def omega(self) -> float:
        return 45.56335 / (1000.0 * self.wavelength_um)

    @property
    def amplitude(self) -> float:
        return self.field_v_per_a / AU_FIELD_V_PER_A

    @property
    def period(self) -> float:
        return 2 * np.pi / self.omega

    def grid(self, dt: float = 0.5) -> np.ndarray:
        half = self.span_fwhm * self.fwhm_cycles * self.period
        return np.arange(-half, half + dt, dt)

    def envelope(self, t: np.ndarray) -> np.ndarray:
        fwhm = self.fwhm_cycles * self.period
        return np.exp(-2 * np.log(2) * (np.asarray(t, float) / fwhm) ** 2)     # field envelope of that intensity FWHM

    def field(self, t: np.ndarray) -> np.ndarray:
        return self.amplitude * self.envelope(t) * np.cos(self.omega * np.asarray(t, float))

    def vector_potential(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        e = self.field(t)
        dt = t[1] - t[0]
        a = -np.concatenate([[0.0], np.cumsum(0.5 * (e[1:] + e[:-1]) * dt)])
        return a - a[-1] * (t - t[0]) / (t[-1] - t[0])                           # A(±∞) = 0


# ------------------------------------------------------------------ semiconductor Bloch equations

def transverse_gap_offsets(transverse: Sequence[TightBindingBands], n_points: int = 0, window: float = 1.0,
                           endpoint: bool = False) -> np.ndarray:
    """Band-gap offsets Σ_⊥ [ε_g,⊥(k_⊥) − ε_g,⊥(0)] on a uniform grid of transverse momenta within ``window`` times
    each transverse half-zone.  For separable bands the field direction then sees the gap raised by this offset, so
    electrons away from Γ in the transverse plane are excited less; ``n_points=0`` keeps only k_⊥ = 0.

    The grid is periodic and Γ-centred, k_j = window · (2π/a)(j − ⌊n/2⌋)/n for j = 0 … n − 1: with ``window=1`` it
    holds every momentum of the transverse zone once (the zone edge ±π/a is one point), so the plain mean over the
    grid is the zone average at that resolution.  ``endpoint=True`` samples ``linspace(−window π/a, window π/a, n)``
    instead, a closed grid that holds both zone edges, so that its plain mean counts the edge twice; it is the grid
    of the stored zone-averaged spectra of ZnO (docs/long_runs/2026-10-10_bunching_photoelectrons)."""
    if not transverse or int(n_points) <= 0:
        return np.zeros(1)
    n = int(n_points)
    grids = []
    for tb in transverse:
        if endpoint:
            k = np.linspace(-window * tb.zone, window * tb.zone, n)
        else:
            k = window * 2.0 * tb.zone * (np.arange(n) - n // 2) / n
        grids.append(tb.band_gap(k) - tb.band_gap(np.array([0.0]))[0])
    mesh = np.meshgrid(*grids, indexing="ij")
    return np.sum(mesh, axis=0).ravel()


def transverse_gap_quadrature(transverse: Sequence[TightBindingBands], n_points: int = 256, n_lines: int = 256) -> tuple:
    """The transverse zone average as a quadrature over the gap offset: ``(offsets, weights)``.

    A quantity of a line that depends on the transverse momentum only through the gap offset Δ, such as its excited
    fraction f(Δ), has the zone average Σ_⊥ f(Δ(k_⊥)) / N over the periodic grid of ``n_points`` momenta per
    transverse direction (:func:`transverse_gap_offsets`).  The offsets of the grid are sorted into ``n_lines``
    classes of equal width between zero and the largest offset; each class that holds momenta gives one line, at
    the mean offset of its momenta and with their share of the grid as its weight (the weights sum to one).  The
    rule is exact for a quantity linear in Δ within each class, so its error falls as the square of the class width.

    Without dephasing the excited fraction of a line oscillates with Δ (multiphoton resonances, with a period of
    about half a photon energy for the eight-cycle shots of ``solids.saturation``), and the classes must resolve
    that period: for ZnO along Γ–M at 3.25 µm the default of 256 lines on 256 points gives the zone-averaged
    carrier density at 0.31 V/Å, just below the critical-density field, to 0.1 % (128 lines: 0.5 %; 64 lines: 6 %;
    64 points per direction: 0.2 %).  With the 1 fs
    dephasing of the spectra the dependence on Δ is smooth and far fewer lines suffice."""
    if not transverse:
        return np.zeros(1), np.ones(1)
    off = transverse_gap_offsets(transverse, int(n_points))
    top = float(off.max())
    m = int(n_lines)
    if m < 1:
        raise ValueError("n_lines must be at least 1")
    if top <= 0.0:
        return np.zeros(1), np.ones(1)
    idx = np.minimum((off / top * m).astype(int), m - 1)
    count = np.bincount(idx, minlength=m)
    total = np.bincount(idx, weights=off, minlength=m)
    keep = count > 0
    return total[keep] / count[keep], count[keep] / off.size


def bloch_lines(bands: TightBindingBands, t: np.ndarray, field: np.ndarray, vector_potential: np.ndarray, *,
                offsets: Sequence[float] = (0.0,), weights: Optional[Sequence[float]] = None,
                t2: Optional[float] = None, n_k: int = 128) -> dict:
    """RK4 integration of the two-band SBE of the module docstring for a set of lines through the zone: the line
    along the field with the gap raised by each of ``offsets`` (and the k·p dipole recomputed), on a K grid of
    ``n_k`` points covering the zone along the field.

    ``t`` is a uniform time grid, ``field`` and ``vector_potential`` the samples of E and A on it (interpolated
    linearly at the half steps), ``t2`` the dephasing time in atomic units (``None``: no dephasing) and ``weights``
    the weights of the lines in the averages (equal by default).  Returns the weighted polarization M_ter(t) and
    carrier velocity M_tra(t) summed over K with the weight dK, the final conduction populations
    (``final_conduction``, lines × K), the excited fraction of every line (``line_excited_fraction``) and their
    weighted average (``excited_fraction``)."""
    t = np.asarray(t, float)
    E = np.asarray(field, float)
    A = np.asarray(vector_potential, float)
    dt = float(t[1] - t[0])
    off = np.atleast_1d(np.asarray(offsets, float))
    wts = np.full(off.size, 1.0 / off.size) if weights is None else np.asarray(weights, float) / float(np.sum(weights))
    K = np.linspace(-bands.zone, bands.zone, int(n_k), endpoint=False)
    gamma = 0.0 if t2 is None else 1.0 / float(t2)
    period = 2.0 * bands.zone
    ktab = np.linspace(-bands.zone, bands.zone, 4097)
    gtab = bands.band_gap(ktab)
    vv_tab, vc_tab = bands.velocities(ktab)
    vtab = vc_tab - vv_tab

    def look(tab, k):
        return np.interp(k, ktab, tab, period=period)

    # the band quantities of the line along every K(t) = K + A(t), tabulated once on the half-step grid; the gap of
    # each line adds its offset, and its k·p dipole follows from its own gap
    th = np.arange(2 * t.size - 1) * (0.5 * dt) + t[0]
    Ah = np.interp(th, t, A)
    Eh = np.interp(th, t, E)
    kh = K[None, :] + Ah[:, None]
    G0 = look(gtab, kh)                                                            # (half step, K)
    V0 = look(vtab, kh)
    col = off[:, None]
    wcol = wts[:, None]
    pi = np.zeros((off.size, K.size), complex)
    nc = np.zeros((off.size, K.size))
    Mter = np.zeros(t.size)
    Mtra = np.zeros(t.size)

    def at(h):
        g = G0[h][None, :] + col                                                   # (line, K)
        return g, np.sqrt(bands.kane / (2.0 * g ** 2))

    def rhs(p, n, g, d, e):
        return -(1j * g + gamma) * p - 1j * e * d * (1.0 - 2.0 * n), -2.0 * e * d * np.imag(p)

    g0, d0 = at(0)
    for i in range(t.size - 1):
        h0, hm, h1 = 2 * i, 2 * i + 1, 2 * i + 2
        gm, dm = at(hm)
        g1, d1 = at(h1)
        k1p, k1n = rhs(pi, nc, g0, d0, Eh[h0])
        k2p, k2n = rhs(pi + 0.5 * dt * k1p, nc + 0.5 * dt * k1n, gm, dm, Eh[hm])
        k3p, k3n = rhs(pi + 0.5 * dt * k2p, nc + 0.5 * dt * k2n, gm, dm, Eh[hm])
        k4p, k4n = rhs(pi + dt * k3p, nc + dt * k3n, g1, d1, Eh[h1])
        pi = pi + dt / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
        nc = nc + dt / 6.0 * (k1n + 2 * k2n + 2 * k3n + k4n)
        Mter[i + 1] = np.sum(wcol * d1 * 2.0 * pi.real)
        Mtra[i + 1] = np.sum(wcol * nc * V0[h1][None, :])
        g0, d0 = g1, d1
    dk = K[1] - K[0]
    per_line = np.mean(nc, axis=1)
    return {"t": t, "field": E, "vector_potential": A, "K": K, "M_ter": Mter * dk, "M_tra": Mtra * dk,
            "final_conduction": nc, "line_excited_fraction": per_line, "excited_fraction": float(wts @ per_line),
            "offsets": off, "weights": wts}


def solve_bloch(bands: TightBindingBands, pulse: MidInfraredPulse, *, t2_fs: Optional[float] = 1.0,
                n_k: int = 128, dt: float = 1.0, transverse: Sequence[TightBindingBands] = (),
                n_transverse: int = 0, transverse_window: float = 1.0, n_lines: int = 0) -> dict:
    """RK4 integration of the two-band SBE on a K grid covering the zone along the field (:func:`bloch_lines`).
    ``t2_fs=None`` means no dephasing.  With ``transverse`` bands and ``n_transverse`` points per transverse
    direction, every transverse momentum of the periodic grid (:func:`transverse_gap_offsets`) is propagated with
    its raised gap (and the correspondingly smaller k·p dipole) and the results are averaged; the default keeps the
    k_⊥ = 0 cut, which has the smallest gap and therefore the strongest excitation.  With ``n_lines > 0`` the
    momenta of the grid are grouped by their gap offset into that many classes and one line per class is propagated
    (:func:`transverse_gap_quadrature`), which converges the zone average of a fine grid at the cost of ``n_lines``
    lines.  Returns the polarization M_ter(t), the carrier velocity M_tra(t), the currents and the final populations."""
    t = pulse.grid(dt)
    E = pulse.field(t)
    A = pulse.vector_potential(t)
    if int(n_lines) > 0 and transverse and int(n_transverse) > 0:
        if transverse_window != 1.0:
            raise ValueError("the quadrature over the gap offset averages the whole transverse zone (transverse_window = 1)")
        off, wts = transverse_gap_quadrature(transverse, n_transverse, n_lines)
    else:
        off, wts = transverse_gap_offsets(transverse, n_transverse, transverse_window), None
    sol = bloch_lines(bands, t, E, A, offsets=off, weights=wts, t2=None if t2_fs is None else float(t2_fs) / AU_TIME_FS, n_k=n_k)
    return {"t": t, "field": E, "vector_potential": A, "K": sol["K"], "M_ter": sol["M_ter"], "M_tra": sol["M_tra"],
            "j_ter": np.gradient(sol["M_ter"], t), "j_tra": sol["M_tra"], "final_conduction": sol["final_conduction"],
            "excited_fraction": sol["excited_fraction"], "n_transverse_points": int(off.size),
            "pulse": pulse, "bands": bands, "t2_fs": t2_fs}


def harmonic_spectrum(sol: dict, eta: np.ndarray, *, part: str = "total") -> np.ndarray:
    """ω²|FT j|² of the interband, intraband or total current on a grid of harmonic orders η = ω/ω_L."""
    t, pulse = sol["t"], sol["pulse"]
    j = {"total": sol["j_ter"] + sol["j_tra"], "inter": sol["j_ter"], "intra": sol["j_tra"]}[part]
    w = pulse.omega * np.asarray(eta, float)
    win = np.hanning(t.size)
    ft = (np.exp(1j * np.outer(w, t)) * win) @ j * (t[1] - t[0])
    return (w**2) * np.abs(ft) ** 2


def peak_contrast(spectrum: np.ndarray, eta: np.ndarray, orders: Sequence[int]) -> float:
    """Mean log-contrast between odd harmonic peaks and the valleys halfway between them — how resolved the comb is."""
    eta = np.asarray(eta, float)
    s = np.log10(np.maximum(spectrum, 1e-300))
    vals = []
    for q in orders:
        if q % 2 == 0:
            continue
        peak = s[int(np.argmin(np.abs(eta - q)))]
        valley = 0.5 * (s[int(np.argmin(np.abs(eta - (q - 1))))] + s[int(np.argmin(np.abs(eta - (q + 1))))])
        vals.append(peak - valley)
    return float(np.mean(vals))


# ------------------------------------------------------------------ displacements of the field modes

def mode_displacements(sol: dict, orders: Sequence[int], *, coupling: float = 1.0, part: str = "total",
                       envelope_weighting: bool = True) -> np.ndarray:
    """χ̄_q of paper Eq. 28, summed over the zone: κ_q ∫ dτ [−M_ter f_q + M_tra F_q] with κ_q = coupling · √q.
    ``part`` selects the interband (``"inter"``), intraband (``"intra"``) or combined contribution;
    ``envelope_weighting=False`` sets f ≡ 1, the limit in which χ̄_q ∝ FT[j](ω_q)/ω_q."""
    t, pulse = sol["t"], sol["pulse"]
    dt = t[1] - t[0]
    f = pulse.envelope(t) if envelope_weighting else np.ones(t.size)
    out = []
    for q in orders:
        wq = pulse.omega * float(q)
        fq = f * np.exp(1j * wq * t)
        Fq = np.concatenate([[0.0], np.cumsum(0.5 * (fq[1:] + fq[:-1]) * dt)])
        if not envelope_weighting:
            Fq = np.exp(1j * wq * t) / (1j * wq)                                  # the antiderivative, exactly
        inter = -np.sum(sol["M_ter"] * fq) * dt
        intra = np.sum(sol["M_tra"] * Fq) * dt
        val = {"total": inter + intra, "inter": inter, "intra": intra}[part]
        out.append(float(coupling) * np.sqrt(float(q)) * val)
    return np.asarray(out, complex)


def displacements_from_current(sol: dict, orders: Sequence[int], *, coupling: float = 1.0) -> np.ndarray:
    """The same displacements from the Fourier transform of the total current, (κ_q / iω_q) FT[j_ter + M_tra](ω_q)
    — valid without envelope weighting, since integrating the polarization term by parts turns it into the
    interband current."""
    t, pulse = sol["t"], sol["pulse"]
    dt = t[1] - t[0]
    out = []
    for q in orders:
        wq = pulse.omega * float(q)
        ph = np.exp(1j * wq * t)
        ft_ter = np.sum(sol["j_ter"] * ph) * dt
        ft_tra = np.sum(sol["M_tra"] * ph) * dt
        out.append(float(coupling) * np.sqrt(float(q)) * (ft_ter + ft_tra) / (1j * wq))
    return np.asarray(out, complex)


def calibrate_coupling(sol: dict, target_abs_chi1: float) -> float:
    """κ₁ that makes |χ̄₁| equal a target — the product of the zone count and the single-photon field, which the
    paper's text leaves open."""
    raw = abs(mode_displacements(sol, [1], coupling=1.0)[0])
    return float(target_abs_chi1) / max(raw, 1e-300)


# ------------------------------------------------------------------ conditioned states and their measures

def conditioned_fundamental(chi: Sequence[complex]) -> dict:
    """The fundamental after conditioning on HHG and projecting the harmonics on their coherent states (paper
    Eq. 36): |χ̄₁⟩ − ξ_IR |ξ_UV|² |0⟩, with its norm and fidelities to |χ̄₁⟩ and to |1⟩."""
    chi = np.asarray(chi, complex)
    x1 = float(abs(chi[0]) ** 2)
    c1 = np.exp(-x1 / 2)
    xi_uv2 = float(np.exp(-np.sum(np.abs(chi[1:]) ** 2)))                      # |ξ_UV|²
    b = c1 * xi_uv2                                                              # weight of |0⟩
    norm = 1.0 - 2.0 * b * c1 + b * b
    f_coh = (1.0 - b * c1) ** 2 / norm
    f_one = x1 * c1 * c1 / norm
    return {"chi1": complex(chi[0]), "weight_vacuum": float(b), "norm": float(norm), "fidelity_coherent": float(f_coh),
            "fidelity_single_photon": float(f_one), "xi_uv_squared": xi_uv2}


def conditioned_fundamental_state(chi: Sequence[complex]):
    """The same state as an exact sum of Gaussians, for its Wigner function and negativity."""
    from ..nongaussian.states import SumOfGaussians
    cf = conditioned_fundamental(chi)
    return SumOfGaussians.coherent_superposition([complex(chi[0]), 0.0], [1.0, -cf["weight_vacuum"]])


def fidelity_closed_forms(x: float) -> dict:
    """With ξ_UV → 1 and x = |χ̄₁|²: F(|χ̄₁⟩) = 1 − e^{−x} and F(|1⟩) = x e^{−x}/(1 − e^{−x})."""
    x = float(x)
    return {"fidelity_coherent": 1.0 - np.exp(-x), "fidelity_single_photon": x * np.exp(-x) / (1.0 - np.exp(-x))}


def displacement_from_fidelities(fidelity_single_photon: Optional[float] = None,
                                 fidelity_coherent: Optional[float] = None) -> dict:
    """Invert the closed forms: the |χ̄₁|² implied by a reported fidelity to |1⟩ and, separately, to |χ̄₁⟩ — two
    readings that must agree if the reported pair is self-consistent."""
    from scipy.optimize import brentq
    out = {}
    if fidelity_coherent is not None:
        out["from_coherent"] = float(-np.log(1.0 - float(fidelity_coherent)))
    if fidelity_single_photon is not None:
        g = lambda x: x * np.exp(-x) / (1.0 - np.exp(-x)) - float(fidelity_single_photon)  # noqa: E731
        out["from_single_photon"] = float(brentq(g, 1e-9, 60.0))
    return out


def mode_linear_entropies(chi: Sequence[complex]) -> dict:
    """Linear entropy 1 − Tr ρ_q² and von Neumann entropy (bits) of every mode of the conditioned multimode state
    ⊗|χ̄_q⟩ − ξ ⊗|0_q⟩ (paper Eqs. 35 and 39), in closed form from the coherent overlaps."""
    chi = np.asarray(chi, complex)
    x = np.abs(chi) ** 2
    if float(x.sum()) < 1e-6:
        # single-excitation limit: one photon shared among the modes with weights p_q, exact to O(Σ|χ|²); the
        # two-branch algebra below would cancel catastrophically here
        p = x / max(float(x.sum()), 1e-300)
        lam = np.clip(np.stack([p, 1 - p]), 1e-300, None)
        return {"linear": 2 * p * (1 - p), "von_neumann_bits": -np.sum(lam * np.log2(lam), axis=0),
                "overlap": float(np.exp(-x.sum() / 2))}
    c = np.exp(-x / 2)
    xi = float(np.prod(c))
    lin, vn = [], []
    for q in range(chi.size):
        r = xi / c[q]
        A = np.array([[1.0, -xi * r], [-xi * r, xi * xi]])
        G = np.array([[1.0, c[q]], [c[q], 1.0]])
        norm = 1.0 - xi * xi
        AG = A @ G / norm
        lin.append(float(1.0 - np.real(np.trace(AG @ AG))))
        w, v = np.linalg.eigh(G)
        Gh = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T
        lam = np.clip(np.linalg.eigvalsh(Gh @ A @ Gh / norm), 1e-300, None)
        vn.append(float(-np.sum(lam * np.log2(lam))))
    return {"linear": np.asarray(lin), "von_neumann_bits": np.asarray(vn), "overlap": xi}


__all__ = ["AU_FIELD_V_PER_A", "MidInfraredPulse", "TightBindingBands", "ZNO_COEFFS", "ZNO_GAP", "bloch_lines", "calibrate_coupling",
           "conditioned_fundamental", "conditioned_fundamental_state", "displacement_from_fidelities", "transverse_gap_offsets",
           "transverse_gap_quadrature", "displacements_from_current", "fidelity_closed_forms", "harmonic_spectrum", "mode_displacements",
           "mode_linear_entropies", "peak_contrast", "solve_bloch", "zno_bands"]
