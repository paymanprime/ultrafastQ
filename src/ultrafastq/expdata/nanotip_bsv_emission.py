# SPDX-License-Identifier: MIT
"""Multiphoton electron emission from a metal nanotip driven by bright squeezed vacuum (Heimerl, Mikhaylov, Meier,
Höllerer, Kaminer, Chekhova & Hommelhoff, 'Multiphoton electron emission with non-classical light',
Nat. Phys. 20, 945 (2024); arXiv:2307.14153).

An order-n multiphoton emission process turns the driver's intensity into an electron rate, N_e ∝ Iⁿ, and Poissonian
counting at fixed intensity is then compounded with the driver's own intensity law P(I).  For coherent light P(I) is
a delta function and the electron counts are Poissonian; for bright squeezed vacuum of M modes the intensity follows
a gamma law of shape M/2, whose heavy tail is inherited — through the n-th power — by the electrons.  That is the
reference's central statement, that the photon statistics is imprinted on the electrons.

Its headline measurement is an extreme event: up to 65 electrons from one pulse at a mean of 0.27 electrons per
pulse, an event whose Poissonian likelihood is 10⁻¹²⁸.  Both numbers are reproduced here exactly, the second in
closed form.  Changing the number of BSV modes tailors the distribution, from the heaviest tail at one mode towards
Poissonian statistics as the modes multiply."""

from __future__ import annotations

import numpy as np

#: the reference's numbers (arXiv:2307.14153): the spatially and spectrally filtered, single-mode (m = 1) BSV of the
#: headline measurement at a mean of 0.27 electrons per pulse, up to 65 electrons in one pulse, the fitted order
#: n = 4.0 ± 0.3 of the BSV data; BSV centred at 1600 nm (the degenerate wavelength of an 800 nm pump), the coherent
#: comparison at 1550 nm; a tungsten needle tip.
HEIMERL = {"mean_electrons": 0.27, "max_electrons": 65, "poisson_log10_likelihood": -128.0,
           "nonlinearity_order": 4, "nonlinearity_order_fit": (4.0, 0.3), "wavelength_nm": 1600.0,
           "coherent_wavelength_nm": 1550.0, "n_modes": 1, "tip": "tungsten"}


def poisson_log10_tail(mean: float, threshold: int) -> float:
    """log₁₀ P(N ≥ threshold) for Poissonian counts of the given mean, by summing in log space."""
    from scipy.special import gammaln
    n = np.arange(int(threshold), int(threshold) + 400)
    logp = -float(mean) + n * np.log(float(mean)) - gammaln(n + 1)
    m = logp.max()
    return float((m + np.log(np.sum(np.exp(logp - m)))) / np.log(10))


def gamma_shape(n_modes: int, driver: str = "bsv") -> float:
    """Shape of the intensity law: M/2 for M-mode bright squeezed vacuum, M for thermal light."""
    return float(n_modes) / 2 if driver == "bsv" else float(n_modes)


def electron_distribution(mean_electrons: float = HEIMERL["mean_electrons"], *, order: int = HEIMERL["nonlinearity_order"],
                          n_modes: int = 1, driver: str = "bsv", n_max: int = 200, n_grid: int = 60001) -> np.ndarray:
    """Electron-number distribution: Poissonian emission at rate ∝ Iⁿ compounded with the driver's intensity law.

    The counts are computed up to max(n_max, 4000) and returned up to ``n_max``, with the last bin holding P(N ≥ n_max):
    the distribution of min(N, n_max), a counter that saturates at n_max.  Its moments are those of the saturated
    counts: at the defaults (0.27 electrons, order 4, one-mode BSV) g2 from it is 125.5, where the uncut law has
    :func:`imprinted_g2` = 183.9.  For moments ask for
    n_max of several thousand (n_max = 4000 gives 182.9: the counts beyond 4000 still carry 0.5 % of ⟨N(N−1)⟩) or use
    :func:`imprinted_g2`; tail probabilities below n_max are exact.  The quadrature costs about 3.5 s at the defaults
    (n_grid intensities × 4001 counts)."""
    from scipy.special import gammaln
    n_internal = max(int(n_max), 4000)          # the compound tail must be resolved before truncation
    ne = np.arange(n_internal + 1)
    if driver == "coherent":
        lam = np.array([float(mean_electrons)])
        w = np.array([1.0])
    else:
        k = gamma_shape(n_modes, driver)
        # integrate in u with x = u²: the gamma density x^{k−1}e^{−kx} is singular at the origin for one-mode BSV
        # (k = ½), and 2u^{2k−1} is not, so the substitution makes the quadrature exact there
        u = np.linspace(1e-12, np.sqrt(250.0), int(n_grid))
        x = u**2
        logw = np.log(2 * u) + (2 * k - 2) * np.log(u) - k * x + k * np.log(k) - gammaln(k)
        dens = np.exp(logw)
        norm = float(np.trapezoid(dens, u))
        w = dens * (u[1] - u[0]) / norm
        scale = float(mean_electrons) / float(np.sum(w * x ** int(order)))
        lam = scale * x ** int(order)
    out = np.zeros(n_internal + 1)
    chunk = 2000
    log_fact = gammaln(ne + 1)
    for c in range(0, lam.size, chunk):
        ll = np.maximum(lam[c:c + chunk], 1e-300)
        logp = ne[None, :] * np.log(ll)[:, None] - ll[:, None] - log_fact[None, :]
        out += (w[c:c + chunk, None] * np.exp(logp)).sum(axis=0)
    out = out / out.sum()
    if int(n_max) < n_internal:                  # keep the truncated tail in the last bin
        head = out[: int(n_max) + 1].copy()
        head[-1] += out[int(n_max) + 1:].sum()
        return head
    return out


def tail_probability(distribution, threshold: int) -> float:
    """P(N ≥ threshold) of an electron-number distribution."""
    p = np.asarray(distribution, float)
    return float(p[int(threshold):].sum())


def electron_statistics(distribution) -> dict:
    """Mean, g⁽²⁾ and Fano factor of the electron counts."""
    p = np.asarray(distribution, float)
    n = np.arange(p.size)
    mean = float(p @ n)
    second = float(p @ (n * (n - 1)))
    var = float(p @ n**2) - mean**2
    return {"mean": mean, "g2": second / mean**2 if mean > 0 else float("nan"),
            "fano": var / mean if mean > 0 else float("nan")}


def imprinted_g2(order: int, n_modes: int = 1, driver: str = "bsv") -> float:
    """Closed form for the electron bunching an order-n process inherits from a gamma intensity law of shape k:
    g⁽²⁾ₑ = Γ(k + 2n)Γ(k)/Γ(k + n)², the driver's statistics seen through the n-th power."""
    from scipy.special import gammaln
    k = gamma_shape(n_modes, driver)
    n = float(order)
    return float(np.exp(gammaln(k + 2 * n) + gammaln(k) - 2 * gammaln(k + n)))


def mode_tailoring(mean_electrons: float = HEIMERL["mean_electrons"], *, order: int = HEIMERL["nonlinearity_order"],
                   threshold: int = 30, modes=(1, 2, 4, 8, 16)) -> dict:
    """Tail probability and bunching as the number of BSV modes grows: the reference's tailoring of the electron
    distribution on demand, which approaches Poissonian statistics as the modes multiply."""
    tails, g2s = [], []
    for m in modes:
        d = electron_distribution(mean_electrons, order=order, n_modes=int(m), n_max=6000)
        tails.append(tail_probability(d, threshold))
        g2s.append(electron_statistics(d)["g2"])
    return {"modes": list(modes), "tail": tails, "g2": g2s,
            "poisson_tail": float(10 ** poisson_log10_tail(mean_electrons, threshold))}


__all__ = ["HEIMERL", "electron_distribution", "electron_statistics", "gamma_shape", "imprinted_g2", "mode_tailoring",
           "poisson_log10_tail", "tail_probability"]
