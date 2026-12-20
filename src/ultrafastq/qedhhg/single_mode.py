# SPDX-License-Identifier: MIT
"""Exact single-mode QED-HHG and its multi-trajectory Ehrenfest approximation (de-la-Peña, Neufeld, Even Tzur, Cohen,
Appel & Rubio, J. Chem. Theory Comput. 21, 283 (2025); arXiv:2409.13614).

The driving mode is quantized.  Electron and photon share one wavefunction Ψ(x, y, t) on a two-dimensional grid — x
the electron coordinate, y the photon coordinate with ŷ = (â + â†)/√(2ω_L) — evolving under (reference Eqs. 1–3)

    Ĥ = −∂²_x/2 + V(x) + (λ²/2)x²  −  ∂²_y/2 + (ω_L²/2)y²  −  λω_L f(t) x y,

whose interaction term is the length-gauge dipole coupling −x̂Ê(t) with Ê(t) = λω_Lf(t)ŷ = λf(t)√(ω_L/2)(â + â†).
The initial state is the electronic ground state times a squeezed coherent state |α₀, ξ⟩ of the mode, a Gaussian in y
of mean √(2/ω_L)α₀ and variance s/(2ω_L), s = e^{2ξ}: s > 1 is phase squeezing (a wide amplitude quadrature) and
s < 1 amplitude squeezing.  The peak field is E₀ = √(2ω_L)λα₀, so λ and α₀ are not independent.

Multi-trajectory Ehrenfest (reference Eqs. 4–9) replaces the photon wavefunction by trajectories sampled from the
state's Wigner function, each driving the electron with the classical field E_j f(t)cos(ω_L t + φ_j),
E_j = √(2ω_L)λ|α^j|, φ_j = −arg α^j, and averages the dipoles.  It therefore keeps the field's statistics but drops
electron–photon entanglement, which is what the reference set out to test.

Note on the reference's Eq. (9): as printed, the Wigner exponent carries no minus sign and puts e^{2ξ} on the
displaced quadrature, which is neither normalizable nor consistent with the paper's own use of s > 1 as phase
squeezing.  The distribution used here is the standard one, W ∝ exp[−2e^{−2ξ}(Re α − α₀)² − 2e^{2ξ}(Im α)²], whose
amplitude variance s/4 grows with s — the behaviour the reference's spectra show."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .atoms import ModelAtom
from .envelopes import duration_jctc, envelope_jctc


def squeezed_coherent_wavefunction(y, alpha0: float, squeezing: float, omega: float) -> np.ndarray:
    """⟨y|α₀, ξ⟩ for a real displacement: a Gaussian of mean √(2/ω)α₀ and variance e^{2ξ}/(2ω)."""
    y = np.asarray(y, float)
    y0 = np.sqrt(2.0 / omega) * float(alpha0)
    var = np.exp(2 * float(squeezing)) / (2 * omega)
    psi = np.exp(-((y - y0) ** 2) / (4 * var)) / (2 * np.pi * var) ** 0.25
    return psi.astype(complex)


def wigner_samples(alpha0: float, squeezing: float, n: int, rng) -> np.ndarray:
    """Draws from the Wigner function of |α₀, ξ⟩: Var(Re α) = e^{2ξ}/4, Var(Im α) = e^{−2ξ}/4."""
    s = np.exp(2 * float(squeezing))
    re = float(alpha0) + np.sqrt(s) / 2 * rng.normal(size=int(n))
    im = np.sqrt(1.0 / s) / 2 * rng.normal(size=int(n))
    return re + 1j * im


def squeezed_moments(alpha0: float, squeezing: float) -> dict:
    """Closed-form moments of |α₀, ξ⟩: ⟨n⟩ = α₀² + sinh²ξ, quadrature variances e^{2ξ}/4 (amplitude) and e^{−2ξ}/4
    (phase), and the peak-field spread ΔE/E₀ = e^{ξ}/(2α₀) that the reference's Appendix A quotes as ΔE ~ λe^{ξ}."""
    xi = float(squeezing)
    return {"mean_photons": float(alpha0) ** 2 + np.sinh(xi) ** 2, "var_amplitude": np.exp(2 * xi) / 4,
            "var_phase": np.exp(-2 * xi) / 4, "field_spread": float(np.exp(xi) / (2 * float(alpha0)))}


def squeezed_fock_mean(alpha0: float, squeezing: float, n_fock: int = 400) -> float:
    """⟨n⟩ of |α₀, ξ⟩ built explicitly in the Fock basis — the route that does not use the closed form."""
    from scipy.linalg import expm
    n = int(n_fock)
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    ad = a.conj().T
    vac = np.zeros(n, complex)
    vac[0] = 1.0
    psi = expm(0.5 * float(squeezing) * (ad @ ad - a @ a)) @ vac
    psi = expm(float(alpha0) * (ad - a)) @ psi
    psi = psi / np.linalg.norm(psi)
    return float(np.real(np.vdot(psi, ad @ a @ psi)))


def squeezed_correlation(order: int, alpha0: float, squeezing: float, n_fock: int = 600) -> float:
    """g^{(n)} = ⟨a†ⁿaⁿ⟩/⟨a†a⟩ⁿ of the initial squeezed coherent state (reference Eq. B1), in the Fock basis."""
    from scipy.linalg import expm
    n = int(n_fock)
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    ad = a.conj().T
    xi = float(squeezing)
    vac = np.zeros(n, complex)
    vac[0] = 1.0
    # sign fixed so that s = e^{2ξ} > 1 widens the amplitude quadrature, matching the coordinate-space state and
    # the Wigner sampler used here (and the reference's use of s > 1 as phase squeezing)
    psi = expm(0.5 * xi * (ad @ ad - a @ a)) @ vac
    psi = expm(float(alpha0) * (ad - a)) @ psi
    psi = psi / np.linalg.norm(psi)
    nn = np.arange(n, dtype=float)
    mean = float(np.real(np.sum(np.abs(psi) ** 2 * nn)))
    v = psi.copy()
    for _ in range(int(order)):
        v = a @ v
    num = float(np.real(np.vdot(v, v)))
    return num / mean ** int(order)


@dataclass
class SingleModeQED:
    """The exact electron–photon problem of the reference on a two-dimensional grid."""

    atom: ModelAtom
    omega: float = 0.057
    alpha0: float = 10.46
    squeezing: float = 0.0
    photon_points: int | None = None
    photon_pad: float = 6.0
    dt: float = 0.05
    cycles: float | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def coupling(self) -> float:
        return self.atom.coupling

    @property
    def field_amplitude(self) -> float:
        """E₀ = √(2ω_L)λα₀ (reference Sec. II A)."""
        return float(np.sqrt(2 * self.omega) * self.coupling * self.alpha0)

    def duration(self) -> float:
        return duration_jctc(self.omega) if self.cycles is None else float(self.cycles) * 2 * np.pi / self.omega

    def envelope(self, t):
        if self.cycles is None:
            return envelope_jctc(t, self.omega)
        T = self.duration()
        return np.sin(np.pi * np.asarray(t, float) / T) ** 2

    def photon_grid(self) -> dict:
        """The photon coordinate grid: wide enough for the state to swing through ±y₀ and fine enough to carry its
        momentum content p_max ≈ ω(|y₀| + pad·σ_y) + pad·σ_p, since the mode oscillates at ω through the pulse."""
        y0 = np.sqrt(2.0 / self.omega) * self.alpha0
        s = np.exp(2 * self.squeezing)
        sigma = np.sqrt(s / (2 * self.omega))
        sigma_p = np.sqrt(self.omega / (2 * s))
        half = abs(y0) + self.photon_pad * sigma
        p_max = self.omega * half + self.photon_pad * sigma_p
        n_needed = int(2 ** np.ceil(np.log2(max(64.0, 2 * half * p_max / np.pi * 2.5))))
        n = max(int(self.photon_points), n_needed) if self.photon_points else n_needed
        y = np.linspace(-half, half, n, endpoint=False)
        dy = y[1] - y[0]
        ky = 2 * np.pi * np.fft.fftfreq(n, d=dy)
        return {"y": y, "dy": dy, "kinetic": 0.5 * ky**2, "y0": y0, "sigma": sigma, "n": n, "p_max": p_max,
                "nyquist": float(np.pi / dy)}

    def initial_state(self) -> np.ndarray:
        """Ψ(x, y, 0): the atom's ground state times the squeezed coherent state of the mode, normalized on the grid."""
        g, ph = self.atom.grid, self.photon_grid()
        psi = self.atom.ground_state(kinetic="spectral")["psi"][:, None] * squeezed_coherent_wavefunction(ph["y"], self.alpha0, self.squeezing, self.omega)[None, :]
        return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * g.spacing * ph["dy"])

    def photon_number(self, psi: np.ndarray) -> float:
        """Mean photon number of the driver mode in a state Ψ(x, y) on the grid, with the field off:
        ⟨n⟩ = (⟨p_y²⟩/ω + ω⟨y²⟩)/2 − 1/2, normalized by the state's norm (after absorption, the photon number of the
        electron that stays on the grid). ⟨p_y²⟩ is computed by an FFT along y (Parseval)."""
        ph = self.photon_grid()
        y = ph["y"]
        w = np.abs(psi) ** 2
        norm = float(np.sum(w))
        y2 = float(np.sum(w * y[None, :] ** 2) / norm)
        pk = np.fft.fft(psi, axis=1)
        p = 2 * np.pi * np.fft.fftfreq(y.size, ph["dy"])
        wk = np.abs(pk) ** 2
        p2 = float(np.sum(wk * p[None, :] ** 2) / np.sum(wk))
        return 0.5 * (p2 / self.omega + self.omega * y2) - 0.5

    def propagate(self, *, keep_state: bool = False, observables: bool = True) -> dict:
        """Split-operator propagation of Ψ(x, y, t); returns the dipole d(t) = ⟨Ψ|x̂|Ψ⟩ and, if asked, the final state."""
        g, ph = self.atom.grid, self.photon_grid()
        x, y = g.x[:, None], ph["y"][None, :]
        kin = g.kinetic[:, None] + ph["kinetic"][None, :]
        v_static = self.atom.static_potential()[:, None] + 0.5 * self.omega**2 * ph["y"][None, :] ** 2
        psi = self.initial_state()
        dt = float(self.dt)
        mask = self.atom.step_mask(dt)[:, None]
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        f = self.envelope(t)
        half_kin = np.exp(-0.5j * dt * kin)
        d = np.empty(n_steps + 1)
        weight = g.spacing * ph["dy"]
        for k in range(n_steps + 1):
            if observables:
                d[k] = float(np.sum(np.abs(psi) ** 2 * x) * weight)
            if k == n_steps:
                break
            v = v_static - self.coupling * self.omega * 0.5 * (f[k] + f[k + 1]) * x * y
            psi = np.fft.ifft2(half_kin * np.fft.fft2(psi))
            psi = psi * np.exp(-1j * dt * v)
            psi = np.fft.ifft2(half_kin * np.fft.fft2(psi))
            psi = psi * mask
        out = {"t": t, "dipole": d, "envelope": f, "norm": float(np.sum(np.abs(psi) ** 2) * weight),
               "field_amplitude": self.field_amplitude, "photon_grid": ph}
        if keep_state:
            out["state"] = psi
        return out

    def semiclassical_dipole(self, field_amplitude: float | None = None, phase: float = 0.0) -> dict:
        """The same electron driven by a classical field E(t) = E f(t)cos(ω t + φ) — one Ehrenfest trajectory."""
        g = self.atom.grid
        e0 = self.field_amplitude if field_amplitude is None else float(field_amplitude)
        psi = self.atom.ground_state(kinetic="spectral")["psi"].copy()             # stationary under the Fourier step
        dt = float(self.dt)
        mask = self.atom.step_mask(dt)
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        f = self.envelope(t)
        e_t = e0 * f * np.cos(self.omega * t + phase)
        half_kin = np.exp(-0.5j * dt * g.kinetic)
        v0 = self.atom.static_potential()
        d = np.empty(n_steps + 1)
        for k in range(n_steps + 1):
            d[k] = float(np.sum(np.abs(psi) ** 2 * g.x) * g.spacing)
            if k == n_steps:
                break
            v = v0 - g.x * 0.5 * (e_t[k] + e_t[k + 1])
            psi = np.fft.ifft(half_kin * np.fft.fft(psi))
            psi = psi * np.exp(-1j * dt * v)
            psi = np.fft.ifft(half_kin * np.fft.fft(psi))
            psi = psi * mask
        return {"t": t, "dipole": d, "envelope": f, "field": e_t}

    def mtef_dipole(self, n_trajectories: int = 64, seed: int = 0) -> dict:
        """Multi-trajectory Ehrenfest: Wigner-sampled trajectories, each a classical propagation, averaged."""
        rng = np.random.default_rng(int(seed))
        alphas = wigner_samples(self.alpha0, self.squeezing, int(n_trajectories), rng)
        acc = None
        for al in alphas:
            r = self.semiclassical_dipole(field_amplitude=np.sqrt(2 * self.omega) * self.coupling * abs(al),
                                          phase=-np.angle(al))
            acc = r["dipole"] if acc is None else acc + r["dipole"]
        return {"t": r["t"], "dipole": acc / len(alphas), "envelope": r["envelope"], "alphas": alphas}


def dipole_spectrum(t, dipole, envelope) -> dict:
    """d(ω) = ∫ d(t)f(t)e^{−iωt}dt on the simulation grid (reference Eq. 10)."""
    t = np.asarray(t, float)
    d = np.asarray(dipole, float) * np.asarray(envelope, float)
    dt = t[1] - t[0]
    spec = np.fft.rfft(d) * dt
    w = 2 * np.pi * np.fft.rfftfreq(t.size, d=dt)
    return {"omega": w, "amplitude": spec}


def harmonic_yield(spectrum: dict, order: int, omega: float) -> float:
    """Y_n = ∫_{(n−1)ω}^{(n+1)ω} ω⁴|d(ω)|²dω (reference Sec. III, even-to-even harmonic window)."""
    w, a = spectrum["omega"], spectrum["amplitude"]
    sel = (w >= (order - 1) * omega) & (w < (order + 1) * omega)
    if not np.any(sel):
        return 0.0
    return float(np.trapezoid(w[sel] ** 4 * np.abs(a[sel]) ** 2, w[sel]))


def normalized_yields(orders, spectra_by_squeezing: dict, omega: float, reference_key=0.0) -> dict:
    """y_n(ξ) = Y_n(ξ)/Y_n(0) for each order and squeezing."""
    ref = {n: harmonic_yield(spectra_by_squeezing[reference_key], n, omega) for n in orders}
    return {k: {n: harmonic_yield(s, n, omega) / ref[n] for n in orders} for k, s in spectra_by_squeezing.items()}


def entanglement_entropy(state, weight_x: float = 1.0, weight_y: float = 1.0) -> dict:
    """Von Neumann entropy of the electron–photon Schmidt spectrum — the correlation MTEF cannot hold."""
    psi = np.asarray(state) * np.sqrt(weight_x * weight_y)
    s = np.linalg.svd(psi, compute_uv=False)
    p = s**2 / np.sum(s**2)
    p = p[p > 1e-16]
    return {"entropy": float(-np.sum(p * np.log(p))), "schmidt_number": float(1.0 / np.sum(p**2)),
            "schmidt_weights": p}


__all__ = ["SingleModeQED", "dipole_spectrum", "entanglement_entropy", "harmonic_yield", "normalized_yields",
           "squeezed_coherent_wavefunction", "squeezed_correlation", "squeezed_fock_mean", "squeezed_moments",
           "wigner_samples"]
