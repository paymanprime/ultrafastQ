# SPDX-License-Identifier: MIT
"""Intraband high-harmonic generation in a crystal driven by quantum light (Gothelf, Lange & Madsen,
Phys. Rev. A 111, 063105 (2025); arXiv:2502.11803).

For a single band ℰ(q) = Σ_l b_l cos(alq), filled symmetrically around q = 0, and a driving mode expanded over coherent
states, the spectrum is the P-weighted average of semiclassical spectra (reference Eq. 32).  In the Floquet limit the
current −2a Σ_l l b_l[Σ_q cos(alq)] sin(alA(t)) with A(t) = 2g₀ω₀^{−1/2}|α| sin(ω₀t − φ) expands in Bessel functions,
and the n-th (odd) harmonic is (Eq. 36)

    S(n) ∝ n² ∫d|α| P(|α|) [Σ_l C_l J_n(l g̃₀|α|)]²,     C_l = l b_l Σ_q cos(alq),   g̃₀ = 2a g₀/√ω₀,

with the radial distribution P(|α|) of the driver (Eq. 38): a delta function for coherent light, nearly one for a
Fock state (whose approximate positive-P, the Husimi function, has a width of ½ around √n), Rayleigh for thermal light
and nearly half-normal for bright squeezed vacuum.  Because J_n(x) vanishes for x < n, the cutoff follows the reach of
P(|α|), γ = l_max g̃₀(μ_P + 3σ_P) (Eq. 39): thermal light and BSV, whose distributions extend far beyond their mean,
reach much higher harmonics than coherent or Fock light of the same mean photon number.  In the perturbative regime
S(n) ∝ g⁽ⁿ⁾(0)⟨N⟩ⁿ (Eq. 42), and the broad distributions leave that regime at lower intensity (Eq. B12).  The generated
field inherits the driver's character (Eqs. 46, 48).

ZnO parameters of the reference (first conduction band along Γ–M, a = 5.32 a.u., b₁…b₅, ten electrons, g₀ = 4×10⁻⁸,
ω₀ = 0.005 a.u., ⟨N⟩ = 7.35×10¹¹) are the defaults.  One correction is recorded: moments of the Husimi function are
antinormally ordered, so for a Fock state ∫Q|α|² = n + 1, not n as the reference's Eq. A2 states — consistently with
its own BSV result cosh²r = sinh²r + 1 — and the Mandel parameter of the approximate representation is exactly 1
rather than 3 + 2/n; the reference's conclusion that this representation misstates photon statistics is unchanged."""

from __future__ import annotations

import numpy as np

ZNO_B = (-0.0814, -0.0024, -0.0048, -0.0003, -0.0009)
ZNO_A = 5.32


def zno_coefficients(*, a: float = ZNO_A, b=ZNO_B, n_cells: int = 10, q_max_index: int = 2) -> np.ndarray:
    """C_l = l b_l Σ_q cos(alq) over the occupied crystal momenta (both spins), l = 1 … len(b)."""
    dq = 2 * np.pi / (n_cells * a)
    q = dq * np.arange(-q_max_index, q_max_index + 1)
    return np.array([(l + 1) * bl * 2 * np.sum(np.cos(a * (l + 1) * q)) for l, bl in enumerate(b)])


def coupling(*, g0: float = 4e-8, omega0: float = 0.005, a: float = ZNO_A) -> float:
    """The lattice-modified coupling g̃₀ = 2a g₀/√ω₀."""
    return 2 * a * g0 / np.sqrt(omega0)


def harmonic_strength(n: int, amplitude, *, C=None, g0t: float | None = None):
    """[Σ_l C_l J_n(l g̃₀|α|)]² for the n-th harmonic at coherent amplitude |α|."""
    from scipy.special import jv
    C = zno_coefficients() if C is None else np.asarray(C)
    g0t = coupling() if g0t is None else g0t
    x = np.asarray(amplitude, float)
    s = sum(c * jv(int(n), (l + 1) * g0t * x) for l, c in enumerate(C))
    return s**2


def intraband_current(theta, amplitude: float, *, C=None, g0t: float | None = None, a: float = ZNO_A):
    """The Floquet-limit current −2a Σ_l C_l sin(l g̃₀|α| sin θ) over the laser phase θ = ω₀t (reference Eq. 34)."""
    C = zno_coefficients() if C is None else np.asarray(C)
    g0t = coupling() if g0t is None else g0t
    th = np.asarray(theta, float)
    return -2 * a * sum(c * np.sin((l + 1) * g0t * float(amplitude) * np.sin(th)) for l, c in enumerate(C))


def fourier_harmonic_strength(n: int, amplitude: float, *, n_grid: int = 8192, a: float = ZNO_A) -> float:
    """[b_n/(−4a)]² with b_n the n-th sine coefficient of the time-domain current over one period — the same quantity
    as :func:`harmonic_strength`, obtained without the Jacobi–Anger expansion."""
    th = np.linspace(0, 2 * np.pi, int(n_grid), endpoint=False)
    bn = 2 * np.mean(intraband_current(th, amplitude) * np.sin(int(n) * th))
    return float((bn / (-4 * a)) ** 2)


def thermal_mean_amplitude(mean_photons: float) -> float:
    """Mean |α| of thermal light in closed form, √(π⟨N⟩)/2 (the mean of the Rayleigh distribution)."""
    return float(np.sqrt(np.pi * float(mean_photons)) / 2)


def radial_moments(driver: str, mean_photons: float) -> dict:
    """Mean μ_P and standard deviation σ_P of |α| under the driver's (approximate) P distribution (Eqs. B13–B14)."""
    from scipy.special import gammaln
    N = float(mean_photons)
    if driver == "coherent":
        return {"mu": np.sqrt(N), "sigma": 0.0}
    if driver == "thermal":
        return {"mu": np.sqrt(np.pi * N) / 2, "sigma": np.sqrt(N * (1 - np.pi / 4))}
    if driver == "fock":                                   # Husimi: |α|² ~ Gamma(n + 1, 1)
        k = N + 1
        if k < 1e6:
            mu = float(np.exp(gammaln(k + 0.5) - gammaln(k)))
            return {"mu": mu, "sigma": float(np.sqrt(max(k - mu**2, 0.0)))}
        # Γ(k+½)/Γ(k) = √k (1 − 1/8k + 1/128k² + …): the log-gamma difference loses precision at large k
        mu = float(np.sqrt(k) * (1 - 1 / (8 * k) + 1 / (128 * k**2)))
        return {"mu": mu, "sigma": float(np.sqrt(0.25 - 1 / (64 * k)))}
    if driver == "bsv":                                    # Husimi of S(r)|0⟩ with sinh²r = N
        r = np.arcsinh(np.sqrt(N))
        vr, vi = (1 + np.exp(-2 * r)) / 4, (1 + np.exp(2 * r)) / 4
        x, w = _bsv_radial(r)
        mu = float(np.sum(w * x))
        return {"mu": mu, "sigma": float(np.sqrt(max(vr + vi - mu**2, 0.0)))}
    raise ValueError("driver must be coherent, fock, thermal or bsv")


def _bsv_radial(r: float, n: int = 40001):
    """Radial Husimi distribution of squeezed vacuum on a grid (weights normalised)."""
    from scipy.special import i0e
    vr, vi = (1 + np.exp(-2 * r)) / 4, (1 + np.exp(2 * r)) / 4
    x = np.linspace(0, 8 * np.sqrt(vi + vr), int(n))
    A, B = 1 / (4 * vr), 1 / (4 * vi)
    dens = x * i0e(x**2 * (A - B)) * np.exp(-2 * B * x**2)
    w = dens / dens.sum()
    return x, w


def radial_distribution(driver: str, mean_photons: float, *, n: int = 40001):
    """(|α| grid, normalised weights) of the radial distribution P(|α|) (Eq. 38)."""
    N = float(mean_photons)
    if driver == "coherent":
        return np.array([np.sqrt(N)]), np.array([1.0])
    if driver == "fock":
        m = radial_moments("fock", N)
        u, wu = np.polynomial.hermite_e.hermegauss(40)
        return m["mu"] + m["sigma"] * u, wu / wu.sum()
    if driver == "thermal":
        x = np.linspace(0, 7 * np.sqrt(N), int(n))
        dens = 2 * x / N * np.exp(-x**2 / N)
        return x, dens / dens.sum()
    if driver == "bsv":
        return _bsv_radial(np.arcsinh(np.sqrt(N)), n)
    raise ValueError("driver must be coherent, fock, thermal or bsv")


def floquet_spectrum(driver: str, mean_photons: float = 7.35e11, orders=None, *, g0: float = 4e-8,
                     omega0: float = 0.005) -> dict:
    """Odd-harmonic strengths S(n) ∝ n² ∫P(|α|)[Σ_l C_l J_n(l g̃₀|α|)]² (reference Eq. 36)."""
    orders = np.arange(1, 81, 2) if orders is None else np.asarray(orders)
    g0t = coupling(g0=g0, omega0=omega0)
    C = zno_coefficients()
    x, w = radial_distribution(driver, mean_photons)
    S = np.array([n**2 * np.sum(w * harmonic_strength(int(n), x, C=C, g0t=g0t)) for n in orders])
    return {"orders": orders, "strength": S}


def predicted_cutoff(driver: str, mean_photons: float = 7.35e11, *, g0: float = 4e-8, omega0: float = 0.005,
                     l_max: int = 5) -> float:
    """γ_cutoff = l_max g̃₀(μ_P + 3σ_P) in harmonic orders (reference Eq. 39)."""
    m = radial_moments(driver, mean_photons)
    return float(l_max * coupling(g0=g0, omega0=omega0) * (m["mu"] + 3 * m["sigma"]))


def perturbative_limit(driver: str, order: int, *, g0: float = 4e-8, omega0: float = 0.005, l_max: int = 5) -> float:
    """Largest mean photon number with μ_P + 3σ_P ≤ n/(9 l_max g̃₀) (reference Eq. B12)."""
    target = order / (9 * l_max * coupling(g0=g0, omega0=omega0))
    ratio = {"coherent": 1.0, "fock": 1.0, "thermal": np.sqrt(np.pi) / 2 + 3 * np.sqrt(1 - np.pi / 4),
             "bsv": np.sqrt(2 / np.pi) + 3 * np.sqrt(1 - 2 / np.pi)}[driver]
    return float((target / ratio) ** 2)


def generated_field_statistics(driver: str, t, *, mean_photons: float = 7.35e11, g0: float = 4e-8,
                               omega0: float = 0.005, n_phase: int = 64, n_radial: int = 48) -> dict:
    """Mean and variance of d²j/dt² over the driver's P distribution — the generated field up to −4/(3c³)
    (reference Eqs. 46 and 48)."""
    t = np.asarray(t, float)
    a = ZNO_A
    b = np.array(ZNO_B)
    dq = 2 * np.pi / (10 * a)
    q = dq * np.arange(-2, 3)
    S_l = np.array([2 * np.sum(np.cos(a * (l + 1) * q)) for l in range(len(b))])
    N = float(mean_photons)
    if driver == "coherent":
        samples = [(np.sqrt(N) * 1j, 1.0)]
    elif driver in ("thermal", "fock"):
        if driver == "thermal":
            u = (np.arange(n_radial) + 0.5) / n_radial
            rad = np.sqrt(-N * np.log(1 - u))
        else:
            rad = np.full(n_radial, radial_moments("fock", N)["mu"])
        ph = 2 * np.pi * (np.arange(n_phase) + 0.5) / n_phase
        samples = [(rr * np.exp(1j * p), 1.0 / (n_radial * n_phase)) for rr in rad for p in ph]
    elif driver == "bsv":
        r = np.arcsinh(np.sqrt(N))
        vr, vi = (1 + np.exp(-2 * r)) / 4, (1 + np.exp(2 * r)) / 4
        u, wu = np.polynomial.hermite_e.hermegauss(n_radial)
        wu = wu / wu.sum()
        samples = [(np.sqrt(vr) * xr + 1j * np.sqrt(vi) * xi, wr * wi) for xr, wr in zip(u, wu) for xi, wi in zip(u, wu)]
    else:
        raise ValueError("driver must be coherent, fock, thermal or bsv")
    mean = np.zeros_like(t)
    second = np.zeros_like(t)
    for al, wgt in samples:
        A = 2 * g0 / np.sqrt(omega0) * (al.real * np.cos(omega0 * t) + al.imag * np.sin(omega0 * t))
        Ad = 2 * g0 / np.sqrt(omega0) * omega0 * (-al.real * np.sin(omega0 * t) + al.imag * np.cos(omega0 * t))
        Add = -omega0**2 * A
        jdd = np.zeros_like(t)
        for l in range(len(b)):
            k = a * (l + 1)
            jdd += -2 * a * (l + 1) * b[l] * S_l[l] * (np.cos(k * A) * k * Add - np.sin(k * A) * (k * Ad) ** 2)
        mean += wgt * jdd
        second += wgt * jdd**2
    return {"mean": mean, "variance": np.maximum(second - mean**2, 0.0)}


def husimi_fock_moments(n: int) -> dict:
    """∫Q_Fock|α|² = n + 1 and ∫Q_Fock|α|⁴ = (n + 1)(n + 2) (antinormal order); the approximate representation's
    Mandel parameter from these moments is exactly 1."""
    m1, m2 = n + 1.0, (n + 1.0) * (n + 2.0)
    return {"first": m1, "second": m2, "mandel_q": (m2 - m1**2) / m1, "reference_mandel_q": 3 + 2 / n}


__all__ = ["coupling", "floquet_spectrum", "fourier_harmonic_strength", "intraband_current", "thermal_mean_amplitude", "generated_field_statistics", "harmonic_strength", "husimi_fock_moments",
           "perturbative_limit", "predicted_cutoff", "radial_distribution", "radial_moments", "zno_coefficients"]
