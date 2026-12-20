# SPDX-License-Identifier: MIT
"""Strong-field pair generation (SFPG): entangled XUV photon pairs from a non-perturbatively driven emitter
(Sloan, Gorlach, Even Tzur, Rivera, Cohen, Kaminer & Soljačić, arXiv:2309.16466).

Many drive photons at ω₀ are converted into a *pair* at ω, ω′ with ω + ω′ = q ω₀ — the two-photon analogue of high-
harmonic generation, and the non-perturbative analogue of SPDC (which is the single stripe q = 1).  Where HHG is first
order in the emitted field and comes from the mean dipole ⟨d(t)⟩,

    dP_HHG/dω = (2α/3π) ω³ |x(ω)|² / c²,                                                            (paper Eq. 1)

SFPG is second order and comes from the *connected, time-ordered* two-time dipole correlation,

    dP_SFPG/dω dω′ = (2α²/9π²) (ω ω′)³ |C_xx(ω, ω′)|² / c⁴,                                         (paper Eq. 2)
    C_xx(t, t′) = ⟨ψ₀| T x(t) x(t′) |ψ₀⟩ − ⟨x(t)⟩⟨x(t′)⟩.

The library already carries the connected kernel K(t, t′) as the second-order object of an emission source
(`correlations`, `qhhg.PairSource`), so SFPG needs no new physics layer: this module adds the continuous-frequency
pair map, its selection rule, its two cutoff laws, the angle–frequency (Cherenkov) phase-matching relation and the
biphoton state (joint spectral amplitude, Schmidt number, heralded attosecond pulse train, HOM coincidence).

What the paper establishes and this module reproduces:
  * **selection rule** — a dynamically symmetric emitter driven monochromatically emits pairs only at *even* q
    (HHG emits only odd harmonics); breaking the symmetry (an ω₀–2ω₀ drive) opens every integer q;
  * **primary cutoff** ω + ω′ ≈ q_c ω₀ with q_c the ordinary HHG cutoff harmonic, because the recollision energy that
    would make one harmonic photon may instead make a pair;
  * **secondary cutoff** ω, ω′ ≲ q_c ω₀ from pairs whose photons are emitted in *different* half cycles — a memory
    effect in C_xx(t, t′) with no counterpart in HHG;
  * **efficiency** — P_pair(ω, ω′) = ½ |C_xx|²/(|x(ω)|²|x(ω′)|²) × P_HHG(ω) P_HHG(ω′) exactly, the precise form of the
    paper's "on the order of the product of the single-photon probabilities" (10⁻¹⁰–10⁻⁶ per harmonic → 10⁻²⁰–10⁻¹²);
  * **angle–frequency correlation** cos θ = (2n²ω − n²qω₀ + n₀²qω₀)/(2 n n₀ ω), whose degenerate point is the
    Cherenkov-type phase-matching angle cos θ₀ = n(ω₀)/n(ω) — SFPG is matched where HHG is not;
  * **quantum state** — a joint spectral amplitude with many anti-correlation stripes (against SPDC's one), a large
    Schmidt number, an attosecond HOM dip, and a heralded photon that is an attosecond pulse train.

Not modelled here: the macroscopic pair yield of a phase-matched gas-filled waveguide (the paper's Fig. 3 numbers),
which needs the propagation stack with a dispersion model per gas; `sfpg_yield_scaling` gives only the P², L² and
per-particle scaling that the yield estimate rests on.  Emitter dipoles come from the library's own engines; the
built-in driven two-level model is the exactly solvable stand-in used for the checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

ALPHA = 1.0 / 137.035999084          # fine-structure constant (atomic units: c = 1/α)


# ------------------------------------------------------------------------------------ emission probabilities

def hhg_emission_probability(x_omega: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """dP_HHG/dω = (2α/3π) ω³ |x(ω)|² / c² (paper Eq. 1), atomic units."""
    c = 1.0 / ALPHA
    return (2 * ALPHA / (3 * np.pi)) * np.asarray(omega, float) ** 3 * np.abs(np.asarray(x_omega)) ** 2 / c**2


def sfpg_emission_probability(c_xx: np.ndarray, omega: np.ndarray, omega_prime: np.ndarray) -> np.ndarray:
    """dP_SFPG/dω dω′ = (2α²/9π²) (ω ω′)³ |C_xx(ω, ω′)|² / c⁴ (paper Eq. 2), atomic units."""
    c = 1.0 / ALPHA
    w = np.asarray(omega, float)[:, None] if np.ndim(c_xx) == 2 else np.asarray(omega, float)
    wp = np.asarray(omega_prime, float)[None, :] if np.ndim(c_xx) == 2 else np.asarray(omega_prime, float)
    return (2 * ALPHA**2 / (9 * np.pi**2)) * (w * wp) ** 3 * np.abs(np.asarray(c_xx)) ** 2 / c**4


def pair_to_single_ratio(c_xx: complex, x_omega: complex, x_omega_prime: complex) -> float:
    """dP_SFPG / (dP_HHG(ω) dP_HHG(ω′)) = ½ |C_xx(ω, ω′)|² / (|x(ω)|² |x(ω′)|²): the exact form of the paper's
    statement that a pair probability is of the order of the product of the two single-photon probabilities."""
    denom = abs(x_omega) ** 2 * abs(x_omega_prime) ** 2
    return float(0.5 * abs(c_xx) ** 2 / denom) if denom > 0 else float("inf")


def pair_yield_estimate(p_hhg_omega: float, p_hhg_omega_prime: Optional[float] = None, *, correlation_ratio: float = 1.0) -> dict:
    """Order-of-magnitude pair probability per particle from the single-harmonic HHG probabilities (paper's
    10⁻¹⁰–10⁻⁶ per harmonic → 10⁻²⁰–10⁻¹² per pair)."""
    p2 = float(p_hhg_omega if p_hhg_omega_prime is None else p_hhg_omega_prime)
    p = 0.5 * float(correlation_ratio) * float(p_hhg_omega) * p2
    return {"pair_probability": p, "log10": float(np.log10(p)) if p > 0 else -np.inf,
            "note": "per particle; macroscopic yields need phase matching (sfpg_yield_scaling)"}


def sfpg_yield_scaling(pressure_atm: float, length_mm: float, *, reference_pressure: float = 1.0,
                       reference_length: float = 1.0) -> dict:
    """Scaling of the phase-matched pair yield with gas pressure and interaction length: N ∝ P² L² (pair emission is
    second order in the atomic density, coherent over the matched length)."""
    return {"yield_factor": float((pressure_atm / reference_pressure) ** 2 * (length_mm / reference_length) ** 2),
            "density_exponent": 2.0, "length_exponent": 2.0}


# ------------------------------------------------------------------------------------ cutoffs and geometry

def sfpg_cutoffs(ip: float, e0: float, omega0: float) -> dict:
    """Primary cutoff ω + ω′ ≈ q_c ω₀ and secondary cutoff ω, ω′ ≲ q_c ω₀ (paper Eqs. 3–4), with q_c the ordinary
    three-step-model cutoff harmonic taken from the library's SFA engine."""
    from ..semiclassical.sfa import cutoff_energy
    ec = cutoff_energy(float(ip), float(e0), float(omega0))
    qc = ec / float(omega0)
    return {"cutoff_energy": float(ec), "q_cutoff": float(qc), "primary_sum_cutoff": float(qc),
            "secondary_single_cutoff": float(qc),
            "note": "primary: one recollision makes the pair; secondary: the two photons come from different half cycles"}


def classify_pair_region(eta: float, eta_prime: float, q_cutoff: float) -> str:
    """Which cutoff region a pair (ω/ω₀, ω′/ω₀) belongs to: ``primary`` (below the sum cutoff), ``secondary``
    (beyond the sum cutoff but each photon below the single-photon cutoff: different half cycles) or ``beyond``."""
    if eta + eta_prime <= q_cutoff:
        return "primary"
    if max(eta, eta_prime) <= q_cutoff:
        return "secondary"
    return "beyond"


def pair_emission_angle(omega: float, q: int, omega0: float, n: float, n0: float) -> dict:
    """cos θ = (2n²ω − n²qω₀ + n₀²qω₀)/(2 n n₀ ω) (paper Eq. 5): the angle at which a pair photon of frequency ω from
    the order-q process is emitted, given the index n at the emitted frequency and n₀ at the pump."""
    w, w0 = float(omega), float(omega0)
    cos_theta = (2 * n**2 * w - n**2 * q * w0 + n0**2 * q * w0) / (2 * n * n0 * w)
    ok = abs(cos_theta) <= 1.0
    return {"cos_theta": float(cos_theta), "theta": float(np.arccos(np.clip(cos_theta, -1, 1))), "allowed": bool(ok),
            "degenerate": bool(abs(w - q * w0 / 2) < 1e-12)}


def cherenkov_angle(n0: float, n: float) -> dict:
    """Phase-matching angle of *degenerate* pairs, cos θ₀ = n(ω₀)/n(ω): the pump phase velocity must exceed that of
    the emitted frequencies, the opposite of the HHG index-matching condition."""
    c = float(n0) / float(n)
    return {"cos_theta": c, "theta": float(np.arccos(np.clip(c, -1, 1))), "phase_matched": bool(abs(c) <= 1.0),
            "note": "SFPG is matched where HHG (n(omega0) = n(omega)) is not"}


# ------------------------------------------------------------------------------------ the driven emitter

def _propagator(gap: float, field_t: np.ndarray, dt: float) -> np.ndarray:
    """U(t) for H(t) = gap (1 − σ_z)/2 + E(t) σ_x, exact on each midpoint step; shape (n_t, 2, 2)."""
    n_t = field_t.size
    U = np.zeros((n_t, 2, 2), complex)
    U[0] = np.eye(2)
    hz = float(gap) / 2.0
    sx = np.array([[0, 1], [1, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    for k in range(1, n_t):
        e = 0.5 * (field_t[k - 1] + field_t[k])
        w = np.hypot(hz, e)
        c, s = np.cos(w * dt), (np.sin(w * dt) / w if w > 0 else dt)
        step = np.exp(-1j * hz * dt) * (c * np.eye(2) - 1j * s * (e * sx - hz * sz))
        U[k] = step @ U[k - 1]
    return U


def driven_two_level_dipole(gap: float, field_t: np.ndarray, t: np.ndarray, *, dipole: Optional[np.ndarray] = None) -> dict:
    """Exact mean dipole ⟨x(t)⟩ and connected time-ordered correlation C_xx(t, t′) of a two-level emitter driven by a
    classical field (the paper's 1D single-atom stand-in).  With x̂ = σ_x and the Heisenberg operator
    x̂_H(t) = U†(t) x̂ U(t), the Gram construction v(t) = x̂_H(t)|ψ₀⟩ gives ⟨x̂_H(t)x̂_H(t′)⟩ = v(t)†v(t′) exactly."""
    X = np.array([[0, 1], [1, 0]], complex) if dipole is None else np.asarray(dipole, complex)
    dt = float(t[1] - t[0])
    U = _propagator(gap, np.asarray(field_t, float), dt)
    psi0 = np.array([1.0, 0.0], complex)
    # v(t) = U†(t) X U(t) |ψ₀⟩
    v = np.einsum("tij,jk,tkl,l->ti", U.conj().transpose(0, 2, 1), X, U, psi0)
    d_mean = np.real(np.einsum("i,ti->t", psi0.conj(), v))
    G = v.conj() @ v.T                                     # G[i, j] = ⟨x_H(t_i) x_H(t_j)⟩
    later = np.triu(np.ones_like(G, dtype=bool))           # time ordering: the later operator stands to the left
    C = np.where(later, G.T, G)                            # C[t, t'] = G[max, min]
    C = C - np.outer(d_mean, d_mean)
    return {"t": np.asarray(t, float), "d_mean": d_mean, "C": C, "propagator": U}


def _hann(n: int) -> np.ndarray:
    return np.hanning(n) if n > 1 else np.ones(1)


def correlation_by_regression(gap: float, field_t: np.ndarray, t: np.ndarray, columns: Sequence[int],
                              *, dipole: Optional[np.ndarray] = None) -> np.ndarray:
    """The connected time-ordered C_xx(t, t′) for the listed t′ columns by quantum regression: propagate the
    "collapsed" state X U(t′)|ψ₀⟩ forward and overlap it with X|ψ(t)⟩.  An independent computation of the same object
    as :func:`driven_two_level_dipole` (which uses the Gram construction), used as a cross-check."""
    X = np.array([[0, 1], [1, 0]], complex) if dipole is None else np.asarray(dipole, complex)
    dt = float(t[1] - t[0])
    U = _propagator(gap, np.asarray(field_t, float), dt)
    psi0 = np.array([1.0, 0.0], complex)
    psi = np.einsum("tij,j->ti", U, psi0)
    d_mean = np.real(np.einsum("ti,ij,tj->t", psi.conj(), X, psi))
    out = np.zeros((t.size, len(columns)), complex)
    for c, j in enumerate(columns):
        phi_j = X @ psi[j]
        phi = np.einsum("tij,jk,k->ti", U, np.linalg.inv(U[j]), phi_j)     # U(t) U†(t_j) |phi_j>
        later = np.arange(t.size) >= j
        col = np.einsum("ti,ij,tj->t", psi.conj(), X, phi)                 # <x_H(t) x_H(t_j)> for t >= t_j
        early = np.conj(col)                                               # time ordering for t < t_j
        out[:, c] = np.where(later, col, early) - d_mean * d_mean[j]
    return out


def _fourier(signal: np.ndarray, t: np.ndarray, omega: np.ndarray, *, window: bool = False) -> np.ndarray:
    w = _hann(t.size) if window else 1.0
    return (np.exp(1j * np.outer(omega, t)) @ (signal * w)) * float(t[1] - t[0])


@dataclass
class SFPGSource:
    """Strong-field pair generation from a driven emitter.  Either give ``gap``/``field`` for the built-in two-level
    model, or pass a precomputed ``d_mean`` and connected ``C`` on the grid ``t`` from any library engine (an
    `EmissionSource`, an SBE run, a TDSE dipole); the pair machinery only needs those two objects."""
    omega0: float = 1.0
    gap: float = 8.0
    amplitude: float = 4.0
    cycles: float = 6.0
    steps_per_cycle: int = 240
    envelope: str = "ramped"            # "ramped" (adiabatic turn-on, flat top), "sin2" or "flat"
    ramp_cycles: float = 2.0
    window: bool = True                 # Hann window in the Fourier transforms (suppresses truncation leakage)
    second_harmonic: float = 0.0        # amplitude of a 2ω₀ component: breaks the dynamical symmetry
    second_harmonic_phase: float = 0.0
    d_mean: Optional[np.ndarray] = None
    C: Optional[np.ndarray] = None
    t_grid: Optional[np.ndarray] = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def t(self) -> np.ndarray:
        if self.t_grid is not None:
            return np.asarray(self.t_grid, float)
        n = int(self.cycles * self.steps_per_cycle)
        return np.arange(n) * (2 * np.pi / self.omega0) / self.steps_per_cycle

    def field(self, t: Optional[np.ndarray] = None) -> np.ndarray:
        t = self.t if t is None else t
        if self.envelope == "flat":
            env = np.ones_like(t)
        elif self.envelope == "sin2":
            env = np.sin(np.pi * t / t[-1]) ** 2
        else:                                            # adiabatic ramp up, flat top, ramp down
            tr = self.ramp_cycles * 2 * np.pi / self.omega0
            env = np.clip(np.minimum(t / tr, (t[-1] - t) / tr), 0.0, 1.0)
            env = np.sin(0.5 * np.pi * env) ** 2
        e = self.amplitude * np.cos(self.omega0 * t)
        if self.second_harmonic:
            e = e + self.second_harmonic * np.cos(2 * self.omega0 * t + self.second_harmonic_phase)
        return e * env

    def dipole(self) -> dict:
        if "dip" not in self._cache:
            if self.C is not None and self.d_mean is not None:
                self._cache["dip"] = {"t": self.t, "d_mean": np.asarray(self.d_mean, float), "C": np.asarray(self.C)}
            else:
                self._cache["dip"] = driven_two_level_dipole(self.gap, self.field(), self.t)
        return self._cache["dip"]

    # ---- spectra
    def harmonic_spectrum(self, eta: np.ndarray) -> dict:
        """The ordinary HHG spectrum dP/dω (paper Eq. 1) of the same emitter, for the selection-rule comparison."""
        d = self.dipole()
        w = self.omega0 * np.asarray(eta, float)
        x = _fourier(d["d_mean"].astype(complex), d["t"], w, window=self.window)
        return {"eta": np.asarray(eta, float), "x_omega": x, "dP_domega": hhg_emission_probability(x, w)}

    def harmonic_parity_contrast(self, orders: Sequence[int] = (3, 5, 7, 9)) -> dict:
        """Mean |x(qω₀)|² on odd against even harmonic orders: the ordinary odd-harmonic selection rule of a
        dynamically symmetric emitter, the single-photon counterpart of the even-q pair rule."""
        orders = tuple(int(q) for q in orders)
        eta = np.array(sorted(set([q for q in orders] + [q + 1 for q in orders])), float)
        hs = self.harmonic_spectrum(eta)
        p = np.abs(hs["x_omega"]) ** 2
        odd = np.array([p[i] for i, q in enumerate(hs["eta"]) if int(round(q)) % 2 == 1])
        even = np.array([p[i] for i, q in enumerate(hs["eta"]) if int(round(q)) % 2 == 0])
        return {"eta": hs["eta"], "power": p, "odd_mean": float(odd.mean()), "even_mean": float(even.mean()),
                "odd_over_even": float(odd.mean() / even.mean()) if even.mean() > 0 else np.inf}

    def pair_correlation_spectrum(self, eta: np.ndarray, eta_prime: Optional[np.ndarray] = None) -> dict:
        """C_xx(ω, ω′) and dP_SFPG/dω dω′ on a grid of η = ω/ω₀ (paper Eq. 2); the stripes sit at η + η′ = q."""
        d = self.dipole()
        t = d["t"]
        eta = np.asarray(eta, float)
        etap = eta if eta_prime is None else np.asarray(eta_prime, float)
        w, wp = self.omega0 * eta, self.omega0 * etap
        win = _hann(t.size) if self.window else np.ones(t.size)
        E1 = np.exp(1j * np.outer(w, t)) * win * float(t[1] - t[0])
        E2 = np.exp(1j * np.outer(wp, t)) * win * float(t[1] - t[0])
        C = E1 @ d["C"] @ E2.T
        return {"eta": eta, "eta_prime": etap, "C": C, "dP": sfpg_emission_probability(C, w, wp)}

    def selection_rule_check(self, q_values: Sequence[int], *, width: float = 0.02, eta_min: float = 2.0) -> dict:
        """Weight of the pair spectrum on the anti-diagonals η + η′ = q for a list of q: for a dynamically symmetric
        emitter only even q survive, the SFPG counterpart of the odd-harmonic rule."""
        eta = np.arange(float(eta_min), max(q_values) - float(eta_min) + 0.051, 0.05)
        sp = self.pair_correlation_spectrum(eta)
        S = np.abs(sp["C"]) ** 2
        tot = np.zeros(len(q_values))
        SUM = eta[:, None] + eta[None, :]
        for i, q in enumerate(q_values):
            mask = np.abs(SUM - q) < width * q
            tot[i] = float(S[mask].sum() / max(mask.sum(), 1))
        even = np.array([t for q, t in zip(q_values, tot) if q % 2 == 0])
        odd = np.array([t for q, t in zip(q_values, tot) if q % 2 == 1])
        return {"q": list(q_values), "weight": tot, "eta_min": float(eta_min), "even_mean": float(even.mean()) if even.size else 0.0,
                "odd_mean": float(odd.mean()) if odd.size else 0.0,
                "even_over_odd": float(even.mean() / odd.mean()) if odd.size and odd.mean() > 0 else np.inf}

    # ---- the biphoton state
    def joint_spectral_amplitude(self, eta: np.ndarray, *, symmetrize: bool = True, q_only: Optional[Sequence[int]] = None,
                                 stripe_width: float = 0.25) -> dict:
        """The normalized biphoton JSA f(ω, ω′) ∝ (ωω′)^{3/2} C_xx(ω, ω′): many anti-correlation stripes, against
        SPDC's single one.  ``q_only`` keeps only the listed stripes η + η′ = q, which is how the SPDC-like
        single-stripe state is obtained for comparison.  Returns the Schmidt spectrum too."""
        sp = self.pair_correlation_spectrum(eta)
        w = self.omega0 * np.asarray(eta, float)
        f = (w[:, None] * w[None, :]) ** 1.5 * sp["C"]
        if q_only is not None:
            eta_a = np.asarray(eta, float)
            total = eta_a[:, None] + eta_a[None, :]
            keep = np.zeros_like(total, dtype=bool)
            for q in q_only:
                keep |= np.abs(total - float(q)) < float(stripe_width)
            f = np.where(keep, f, 0.0)
        if symmetrize:
            f = 0.5 * (f + f.T)
        f = f / np.linalg.norm(f)
        s = np.linalg.svd(f, compute_uv=False)
        lam = s**2 / np.sum(s**2)
        nz = lam[lam > 1e-15]
        return {"eta": np.asarray(eta, float), "jsa": f, "schmidt_weights": lam, "stripes": None if q_only is None else list(q_only),
                "schmidt_number": float(1.0 / np.sum(lam**2)),
                "entanglement_entropy": float(-np.sum(nz * np.log2(nz)))}

    def stripe_census(self, eta: np.ndarray, q_values: Sequence[int], *, stripe_width: float = 0.25,
                      contrast_threshold: float = 10.0) -> dict:
        """How many anti-correlation stripes the biphoton carries: the weight of the JSA on each η + η′ = q, and the
        number of them above a fraction of the strongest.  SPDC has one stripe; SFPG carries many."""
        js = self.joint_spectral_amplitude(eta)
        eta_a = np.asarray(eta, float)
        total = eta_a[:, None] + eta_a[None, :]
        P = np.abs(js["jsa"]) ** 2

        def band(centre):
            m = np.abs(total - float(centre)) < stripe_width
            return float(P[m].mean()) if m.any() else 0.0

        w = np.array([band(q) for q in q_values])
        bg = np.array([0.5 * (band(q + 0.5) + band(q - 0.5)) for q in q_values])
        contrast = np.where(bg > 0, w / np.maximum(bg, 1e-300), np.inf)
        frac = w / max(w.max(), 1e-300)
        return {"q": list(q_values), "weight": w, "background": bg, "contrast": contrast, "fraction": frac,
                "n_stripes": int(np.sum((contrast > float(contrast_threshold)) & (frac > 1e-3))),
                "contrast_threshold": float(contrast_threshold),
                "schmidt_number": js["schmidt_number"], "entanglement_entropy": js["entanglement_entropy"]}

    def heralded_photon(self, eta: np.ndarray, eta_herald: float, *, q_range: Optional[Sequence[int]] = None,
                        threshold: float = 1e-3, contrast_threshold: float = 10.0) -> dict:
        """Herald on one photon at ω: its partners sit on the stripes that carry weight, ω′ = qω₀ − ω, so the heralded
        photon is a frequency comb — an attosecond pulse train carried by a single photon.  The allowed q are measured
        from the biphoton itself (:meth:`stripe_census`), not assumed: a dynamically symmetric emitter gives only even
        q, hence a comb spaced 2ω₀ and a half-cycle train, while breaking the symmetry gives every q, spacing ω₀ and a
        full-cycle train."""
        eta_a = np.asarray(eta, float)
        qs = list(q_range) if q_range is not None else list(range(int(np.ceil(2 * eta_a[0])), int(np.floor(2 * eta_a[-1])) + 1))
        cen = self.stripe_census(eta_a, qs, contrast_threshold=contrast_threshold)
        allowed = [q for q, c, f in zip(cen["q"], cen["contrast"], cen["fraction"])
                   if c > float(contrast_threshold) and f > float(threshold)]
        partners = np.array([q - float(eta_herald) for q in allowed])
        partners = np.sort(partners[(partners >= eta_a[0]) & (partners <= eta_a[-1])])
        spacing = float(np.median(np.diff(partners))) if partners.size > 1 else float("nan")
        js = self.joint_spectral_amplitude(eta_a)
        k = int(np.argmin(np.abs(eta_a - float(eta_herald))))
        amp = js["jsa"][k]
        amp = amp / max(np.linalg.norm(amp), 1e-300)
        drive_period = 2 * np.pi / self.omega0
        period = float(2 * np.pi / (spacing * self.omega0)) if spacing == spacing and spacing > 0 else float("nan")
        tau = np.linspace(-1.5 * drive_period, 1.5 * drive_period, 1201)
        inten = np.abs(np.exp(-1j * np.outer(tau, self.omega0 * eta_a)) @ amp) ** 2
        inten = inten / inten.max()
        return {"eta": eta_a, "amplitude": amp, "tau": tau, "intensity": inten, "allowed_q": allowed,
                "partners": partners, "comb_spacing": spacing, "train_period": period,
                "drive_period": float(drive_period), "herald": float(eta_herald)}

    def hom_coincidence(self, eta: np.ndarray, delays: np.ndarray) -> dict:
        """Hong--Ou--Mandel coincidence probability P(τ) = ½[1 − Re ∫∫ f(ω,ω′) f*(ω′,ω) e^{i(ω−ω′)τ}] of the SFPG
        biphoton: an attosecond dip at zero delay, with fringes from the simultaneous presence of many orders q."""
        js = self.joint_spectral_amplitude(eta)
        f = js["jsa"]
        w = self.omega0 * js["eta"]
        dw = float(w[1] - w[0])
        delays = np.asarray(delays, float)
        prod = f * f.conj().T
        out = np.array([float(0.5 * (1.0 - np.real(np.sum(prod * np.exp(1j * np.outer(w, np.ones_like(w)) * tau
                                                                        - 1j * np.outer(np.ones_like(w), w) * tau))))) for tau in delays])
        return {"delays": delays, "coincidence": out, "dip_depth": float(1.0 - out.min() / max(out.max(), 1e-300)),
                "zero_delay": float(out[int(np.argmin(np.abs(delays)))]), "domega": dw}


def sfpg_from_pair_source(source, eta: np.ndarray) -> dict:
    """Continuous-frequency SFPG map from any library `qhhg.PairSource` (its connected kernel K(t, t′) is exactly the
    C_xx of the paper), so an SBE, TDSE or SFA emitter feeds the pair machinery unchanged."""
    d = {"t": source.t, "d_mean": np.asarray(source.d_mean, float), "C": np.asarray(source.kernel)}
    src = SFPGSource(omega0=source.omega, d_mean=d["d_mean"], C=d["C"], t_grid=d["t"])
    return {"source": src, "spectrum": src.pair_correlation_spectrum(eta)}


__all__ = ["ALPHA", "SFPGSource", "cherenkov_angle", "classify_pair_region", "correlation_by_regression", "driven_two_level_dipole",
           "hhg_emission_probability", "pair_emission_angle", "pair_to_single_ratio", "pair_yield_estimate",
           "sfpg_cutoffs", "sfpg_emission_probability", "sfpg_from_pair_source", "sfpg_yield_scaling"]
