# SPDX-License-Identifier: MIT
"""Strong-field ionization rates valid from the multiphoton to the tunnelling regime, with saturation over the pulse
and the barrier-suppression limit, for classical and quantum drivers.

**Rate.**  The cycle-averaged Perelomov–Popov–Terent'ev (PPT) rate of an atom with ionization potential I_p and
asymptotic charge Z in a linearly polarized field of amplitude E and frequency ω (atomic units),

    w = C²_{n*l*} f_{lm} I_p √(6/π) (2E₀/E)^{2n*−|m|−3/2} (1+γ²)^{|m|/2+3/4} A_m(ω,γ) exp[−(2E₀/3E) g(γ)],

with E₀ = (2I_p)^{3/2}, n* = Z/√(2I_p), l* = n* − 1, the Keldysh parameter γ = ω√(2I_p)/E,
g(γ) = (3/2γ)[(1 + 1/2γ²) arcsinh γ − √(1+γ²)/2γ] and the photon-channel sum of Perelomov, Popov & Terent'ev (Sov.
Phys. JETP 23, 924 (1966)),
A_m = (4/√(3π)|m|!) (γ²/(1+γ²)) Σ_{n≥ν} e^{−α(n−ν)} ξ_m(√(β(n−ν))), ν = (I_p+U_p)/ω, α = 2[arcsinh γ − γ/√(1+γ²)],
β = 2γ/√(1+γ²), over the integers n ≥ ν, with ξ_0 the Dawson function.

**The channel sum of the library.**  By default the sum is taken from the next integer threshold k_min = ⌈ν⌉, with
n − ν replaced by k − k_min: Σ_{j≥0} e^{−αj} ξ_0(√(βj)).  This is the value of the published sum at a channel closing
(ν an integer) and its minimum over a closing period: a lower envelope of the published rate that is smooth in the
field, where the published rate rises above it between two closings, by a factor that depends on γ and on the offset
⌈ν⌉ − ν and reaches 1.13 at γ = 0.6, 1.49 at γ = 1.1, 2.6 at γ = 2 and 4.2 at γ = 2.9.  ``ppt_rate(...,
channel_sum="ppt")`` evaluates the published sum with the fractional offset; the rate tables, the shell rates and the
nonadiabatic factors of :func:`instantaneous_rate` hold the default.
As γ → 0 both sums reduce to the cycle-averaged Ammosov–Delone–Krainov rate.  For γ ≫ 1 the default grows as
I^{I_p/ω} and the published sum as I^{K−n*} with K = ⌈ν⌉ photons to the lowest open channel (the quasi-static Coulomb
factor (2E₀/E)^{2n*} lowers the perturbative order K by n*).

**Saturation.**  Ionization over a pulse is P = 1 − exp(−∫w[E(t)]dt) with the cycle-averaged rate on the envelope, so
that probabilities never exceed one.

**Barrier suppression.**  Above E_BSI = I_p²/4Z the barrier no longer exists and the tunnelling picture behind PPT
fails; every ensemble result reports the fraction of the driver's shots whose peak field exceeds E_BSI.

**Quantum drivers.**  For thermal and bright-squeezed-vacuum drivers the ionization probability is averaged over the
shot-to-shot peak intensity (exponential for thermal light, a gamma law of shape M/2 for M-mode BSV), which is the
intensity-only form of the Husimi–Kano average; enhancements are ratios of probabilities, not of rates."""

from __future__ import annotations

import numpy as np
from scipy.special import dawsn
from scipy.special import gamma as gamma_fn

AU_INTENSITY_W_CM2 = 3.50944758e16
AU_TIME_FS = 0.02418884326585747


def keldysh_parameter(field, omega: float, ionization_potential: float):
    """γ = ω√(2I_p)/E."""
    return float(omega) * np.sqrt(2.0 * float(ionization_potential)) / np.asarray(field, float)


def barrier_suppression_field(ionization_potential: float, charge: float = 1.0) -> float:
    """E_BSI = I_p²/4Z, the field at which the Coulomb barrier drops below the bound level."""
    return float(ionization_potential) ** 2 / (4.0 * float(charge))


def _prefactor(ionization_potential, charge, l, m):
    ip = float(ionization_potential)
    n_star = float(charge) / np.sqrt(2 * ip)
    l_star = n_star - 1.0
    c2 = 2 ** (2 * n_star) / (n_star * gamma_fn(n_star + l_star + 1) * gamma_fn(n_star - l_star))
    f_lm = (2 * l + 1) * gamma_fn(l + abs(m) + 1) / (2 ** abs(m) * gamma_fn(abs(m) + 1) * gamma_fn(l - abs(m) + 1))
    return c2, f_lm, n_star


def adk_rate(field, ionization_potential: float = 0.5, charge: float = 1.0, l: int = 0, m: int = 0):
    """Cycle-averaged ADK rate, the γ → 0 limit of :func:`ppt_rate`."""
    e = np.maximum(np.asarray(field, float), 1e-12)
    ip = float(ionization_potential)
    c2, f_lm, n_star = _prefactor(ip, charge, l, m)
    e0 = (2 * ip) ** 1.5
    return c2 * f_lm * ip * np.sqrt(6 / np.pi) * (2 * e0 / e) ** (2 * n_star - abs(m) - 1.5) * np.exp(-2 * e0 / (3 * e))


def _g(gam):
    return 1.5 / gam * ((1 + 0.5 / gam**2) * np.arcsinh(gam) - np.sqrt(1 + gam**2) / (2 * gam))


CHANNEL_SUMS = ("closing", "ppt")


def _a_m(omega, ip, e, gam, max_terms=400000, channel_sum="closing"):
    """Photon-channel sum A_0 of the m = 0 kernel (the Dawson function).  ``channel_sum="closing"``: the sum taken from
    the next integer threshold, Σ_{j≥0} e^{−αj} ξ_0(√(βj)), the value of the published sum at a channel closing and its
    minimum over a closing period; ``"ppt"``: the published sum Σ_{n≥ν} e^{−α(n−ν)} ξ_0(√(β(n−ν))) with the
    fractional offset of the threshold ν = (I_p+U_p)/ω.  For γ < 0.03 either sum has converged to its tunnelling limit
    A_0 = 1 (to better than 0.2%)."""
    if channel_sum not in CHANNEL_SUMS:
        raise ValueError(f"channel_sum must be one of {CHANNEL_SUMS}, not {channel_sum!r}")
    if gam < 0.03:
        return 1.0
    alpha = 2 * (np.arcsinh(gam) - gam / np.sqrt(1 + gam**2))
    beta = 2 * gam / np.sqrt(1 + gam**2)
    n_terms = int(min(max(60.0 / max(alpha, 1e-12), 200), max_terms))
    j = np.arange(n_terms, dtype=float)
    if channel_sum == "ppt":
        nu = (ip + e**2 / (4 * omega**2)) / omega
        j = j + (np.ceil(nu) - nu)               # n − ν for the integers n ≥ ν
    terms = np.exp(-alpha * j) * dawsn(np.sqrt(beta * j))
    return 4 / np.sqrt(3 * np.pi) * gam**2 / (1 + gam**2) * terms.sum()


def ppt_rate(field, omega: float = 0.057, ionization_potential: float = 0.5, charge: float = 1.0, m: int = 0, *,
             channel_sum: str = "closing"):
    """Cycle-averaged PPT rate (atomic units) of an s level (l = m = 0; another ``m`` raises ``ValueError``: the
    shells with l > 0 are in :mod:`~ultrafastq.strong_field.shells`).

    ``channel_sum="closing"`` (the default, which the rate tables, the shell rates and the nonadiabatic factors of
    :func:`instantaneous_rate` use) takes the photon-channel sum from the next integer threshold: the value of the
    published sum at a channel closing and its minimum over a closing period, smooth in the field.
    ``channel_sum="ppt"`` is the published sum with the fractional offset of the threshold (I_p+U_p)/ω, which
    oscillates above it with the channel closings (module docstring)."""
    if int(m) != 0:
        raise ValueError("ppt_rate describes an s level, whose magnetic quantum number is 0; for l > 0 use "
                         "strong_field.shells.shell_ppt_rate")
    if channel_sum not in CHANNEL_SUMS:
        raise ValueError(f"channel_sum must be one of {CHANNEL_SUMS}, not {channel_sum!r}")
    e_arr = np.atleast_1d(np.asarray(field, float))
    ip = float(ionization_potential)
    c2, f_lm, n_star = _prefactor(ip, charge, 0, m)
    e0 = (2 * ip) ** 1.5
    out = np.zeros_like(e_arr)
    for i, e in enumerate(e_arr):
        if e <= 0:
            continue
        gam = float(omega) * np.sqrt(2 * ip) / e
        a_m = _a_m(float(omega), ip, e, gam, channel_sum=channel_sum)
        out[i] = (c2 * f_lm * ip * np.sqrt(6 / np.pi) * (2 * e0 / e) ** (2 * n_star - abs(m) - 1.5)
                  * (1 + gam**2) ** (abs(m) / 2 + 0.75) * a_m * np.exp(-2 * e0 / (3 * e) * _g(gam)))
    return out if np.ndim(field) else float(out[0])


class RateTable:
    """PPT (or ADK) rate tabulated on a logarithmic intensity grid and interpolated in log–log, so that ensembles of
    many shots and pulse integrals are cheap.  Intensities in atomic units.  The PPT table holds the default channel
    sum of :func:`ppt_rate` (taken from the next integer threshold), which is smooth in the intensity.

    Outside the grid (below ``i_min``, 3.5e11 W/cm² by default, or above ``i_max``) the rate continues in log–log with
    the slope of the table at that end: below the grid this is the multiphoton power law that the PPT rate follows
    there (I^8.7 at the edge for hydrogen at 800 nm, I^{I_p/ω} in the limit; for ADK the local power of its
    exponential), so that a weaker shot ionizes less.  :meth:`outside` gives the shares of a set of intensities below and above the grid, which
    :func:`ensemble_probability` reports for the peaks of the shots."""

    def __init__(self, omega: float = 0.057, ionization_potential: float = 0.5, charge: float = 1.0,
                 model: str = "ppt", i_min: float = 1e-5, i_max: float = 3.0, n: int = 360):
        self.omega, self.ip, self.charge, self.model = float(omega), float(ionization_potential), float(charge), model
        self.log_i = np.linspace(np.log(i_min), np.log(i_max), int(n))
        e = np.sqrt(np.exp(self.log_i))
        w = ppt_rate(e, omega, ionization_potential, charge) if model == "ppt" else adk_rate(e, ionization_potential, charge)
        self.log_w = np.log(np.maximum(w, 1e-300))

    def __call__(self, intensity):
        li = np.log(np.maximum(np.asarray(intensity, float), 1e-300))
        lw = np.interp(li, self.log_i, self.log_w)
        for edge, inner, side in ((0, 1, li < self.log_i[0]), (-1, -2, li > self.log_i[-1])):
            if np.any(side):
                slope = (self.log_w[inner] - self.log_w[edge]) / (self.log_i[inner] - self.log_i[edge])
                lw = np.where(side, self.log_w[edge] + slope * (li - self.log_i[edge]), lw)
        with np.errstate(under="ignore"):
            return np.exp(lw)

    def outside(self, intensity) -> tuple:
        """The shares of the intensities (a.u.) that lie below and above the tabulated grid, where the rate is the
        power-law continuation of the table."""
        li = np.log(np.maximum(np.atleast_1d(np.asarray(intensity, float)), 1e-300))
        return float(np.mean(li < self.log_i[0])), float(np.mean(li > self.log_i[-1]))


def pulse_probability(peak_intensity, table: RateTable, fwhm_fs: float = 30.0, n_t: int = 161):
    """Ionization probability over a Gaussian pulse (intensity FWHM ``fwhm_fs``), 1 − exp(−∫w dt), for one or many
    peak intensities in atomic units.  Intensities outside the table's grid, in the wings of every pulse and for weak
    shots at their peak, take the table's power-law continuation."""
    i0 = np.atleast_1d(np.asarray(peak_intensity, float))
    tau = float(fwhm_fs) / AU_TIME_FS
    t = np.linspace(-1.5 * tau, 1.5 * tau, int(n_t))
    env = np.exp(-4 * np.log(2) * (t / tau) ** 2)
    rates = table(i0[:, None] * env[None, :])
    integral = np.trapezoid(rates, t, axis=1)
    p = -np.expm1(-integral)
    return p if np.ndim(peak_intensity) else float(p[0])


def sample_peak_intensities(driver: str, mean_intensity: float, *, modes: float = 1.0, n: int = 200000, seed: int = 0):
    """Shot-to-shot peak intensities of a driver: constant (coherent), exponential (thermal) or a gamma law of shape
    M/2 (M-mode bright squeezed vacuum, g⁽²⁾ = 1 + 2/M)."""
    rng = np.random.default_rng(int(seed))
    mu = float(mean_intensity)
    if driver == "coherent":
        return np.full(int(n), mu)
    if driver == "thermal":
        return rng.exponential(mu, int(n))
    if driver == "bsv":
        k = float(modes) / 2.0
        return rng.gamma(k, mu / k, int(n))
    raise ValueError(driver)


def ensemble_probability(mean_intensity: float, driver: str, table: RateTable, *, modes: float = 1.0,
                         fwhm_fs: float = 30.0, n: int = 100000, seed: int = 0, over_barrier: str = "saturate") -> dict:
    """Driver-averaged ionization probability with the validity diagnostics: the Keldysh parameter at the mean, the
    fraction of shots above the barrier-suppression field and the share of the ionization they carry, and the shares
    of the shots whose peak intensity lies below and above the table's grid (``"fraction_below_table"``,
    ``"fraction_above_table"``), where the rate is the table's power-law continuation.  Shots above
    E_BSI are counted as fully ionized (``over_barrier="saturate"``), which makes their contribution independent of
    the rate model; ``"ppt"`` keeps the PPT value there instead, for comparison."""
    i = sample_peak_intensities(driver, mean_intensity, modes=modes, n=n, seed=seed)
    p = pulse_probability(i, table, fwhm_fs)
    e_bsi = barrier_suppression_field(table.ip, table.charge)
    above = np.sqrt(i) > e_bsi
    if over_barrier == "saturate":
        p = np.where(above, 1.0, p)
    mean_p = float(np.mean(p))
    below_table, above_table = table.outside(i)
    return {"probability": mean_p, "fraction_above_bsi": float(np.mean(above)),
            "ionization_share_above_bsi": float(np.sum(p[above]) / max(np.sum(p), 1e-300)),
            "keldysh_at_mean": float(keldysh_parameter(np.sqrt(mean_intensity), table.omega, table.ip)),
            "effective_intensity": float(np.sum(i * p) / max(np.sum(p), 1e-300)),
            "fraction_below_table": below_table, "fraction_above_table": above_table}


def saturation_intensity(table: RateTable, fwhm_fs: float = 30.0, level: float = 0.5) -> float:
    """Peak intensity (a.u.) at which a coherent pulse ionizes with probability ``level``."""
    from scipy.optimize import brentq
    return float(np.exp(brentq(lambda li: pulse_probability(np.exp(li), table, fwhm_fs) - level,
                               table.log_i[0], table.log_i[-1])))


def tail_fraction(threshold_over_mean: float, driver: str = "bsv", modes: float = 1.0) -> float:
    """Probability that a shot exceeds ``threshold_over_mean`` times the mean intensity: e^{−x} for thermal light,
    the regularized upper incomplete gamma Q(M/2, Mx/2) for M-mode BSV (erfc √(x/2) for M = 1)."""
    from scipy.special import gammaincc
    x = float(threshold_over_mean)
    if driver == "thermal":
        return float(np.exp(-x))
    k = float(modes) / 2.0
    return float(gammaincc(k, k * x))


def probability_enhancement(mean_intensity: float, driver: str, table: RateTable, **kw) -> dict:
    """⟨P⟩ of a quantum driver over P of a coherent pulse of the same mean intensity, with the diagnostics."""
    q = ensemble_probability(mean_intensity, driver, table, **kw)
    c = pulse_probability(float(mean_intensity), table, kw.get("fwhm_fs", 30.0))
    from ..ensembles.ordering import average_validity
    return {**q, "coherent_probability": float(c), "enhancement": q["probability"] / max(c, 1e-300),
            "valid": bool(q["ionization_share_above_bsi"] < 0.1),
            "ordering": average_validity(driver)}


def effective_intensity_ratio(mean_intensity: float, driver: str, table: RateTable, **kw) -> float:
    """Ionization-weighted intensity over the mean, ⟨I P(I)⟩/(⟨P⟩⟨I⟩): the intensity at which the electrons are
    born, which angular-streaking momentum peaks measure."""
    q = ensemble_probability(mean_intensity, driver, table, **kw)
    return q["effective_intensity"] / float(mean_intensity)


def validity_map(mean_intensities, table: RateTable, *, driver: str = "bsv", modes: float = 1.0, **kw) -> dict:
    """Keldysh parameter at the mean, peak field over E_BSI, and the ionization share from above-barrier shots."""
    rows = [ensemble_probability(float(i), driver, table, modes=modes, **kw) for i in mean_intensities]
    return {"mean_intensity": np.asarray(mean_intensities, float),
            "keldysh": np.array([r["keldysh_at_mean"] for r in rows]),
            "field_over_bsi": np.sqrt(np.asarray(mean_intensities, float)) / barrier_suppression_field(table.ip, table.charge),
            "fraction_above_bsi": np.array([r["fraction_above_bsi"] for r in rows]),
            "ionization_share_above_bsi": np.array([r["ionization_share_above_bsi"] for r in rows])}


__all__ = ["HYDROGEN_EXACT_STATIC_RATES", "hydrogen_static_correction", "instantaneous_rate", "AU_INTENSITY_W_CM2", "RateTable", "adk_rate", "barrier_suppression_field", "effective_intensity_ratio",
           "ensemble_probability", "keldysh_parameter", "saturation_intensity", "tail_fraction", "ppt_rate", "probability_enhancement", "pulse_probability",
           "sample_peak_intensities", "validity_map"]


#: The table of static-field ionization rates of ground-state hydrogen (atomic units) that the rate models
#: ``exact_static`` and ``ppt_exact`` interpolate (:func:`hydrogen_static_correction`): the complex-scaling widths of
#: the 1s Stark resonance with the rounding of their source, the table of Peng & Starace (J. Chem. Phys. 125, 154311
#: (2006), Table IV) from Scrinzi's calculations, and at F = 0.04 the Floquet value 0.162e-3 fs⁻¹. It lies within 0.7 %
#: of the accurate widths, which ``benchmarks.external.HYDROGEN_STATIC_RATES`` holds to five digits (3.8927e-6,
#: 5.1508e-4, 4.5397e-3, 1.4538e-2 and 5.5949e-1): +0.70 % at F = 0.04, -0.26 % at 0.10 and +0.09 % at 0.5, which is
#: 0.07 % in the saturation intensity of ``ppt_exact`` (800 nm, 8 cycles).
HYDROGEN_EXACT_STATIC_RATES = {0.04: 3.92e-6, 0.06: 5.1508e-4, 0.08: 4.5397e-3, 0.10: 1.45e-2, 0.50: 5.60e-1}


def _adk_static_hydrogen(F):
    F = np.maximum(np.asarray(F, float), 1e-12)
    return 4.0 / F * np.exp(-2.0 / (3.0 * F))


def hydrogen_static_correction(F) -> np.ndarray:
    """Ratio of the exact static rate of hydrogen to the static ADK rate 4/F e^{−2/3F}, interpolated in log F between
    the tabulated fields (0.68 at F = 0.04 falling to 0.26 at 0.5) and held constant outside them."""
    f_tab = np.array(sorted(HYDROGEN_EXACT_STATIC_RATES))
    r_tab = np.array([HYDROGEN_EXACT_STATIC_RATES[f] for f in f_tab]) / _adk_static_hydrogen(f_tab)
    lf = np.log(np.clip(np.maximum(np.asarray(F, float), 1e-12), f_tab[0], f_tab[-1]))
    return np.exp(np.interp(lf, np.log(f_tab), np.log(r_tab)))


def instantaneous_rate(E_t, *, ionization_potential: float = 0.5, omega: float = 0.057, model: str = "adk") -> np.ndarray:
    """Instantaneous ionization rate Γ[E(t)] for depletion inside a time-domain response.

    ``model="adk"``: the quasi-static ADK rate 4κ⁵/|E|·exp(−2κ³/3|E|) (hydrogen-like s state). ``model="exact_static"``:
    ADK times :func:`hydrogen_static_correction` — the exact static rates of hydrogen, which ADK overestimates 1.5 to
    3.8 times between 0.04 and 0.5 a.u. (hydrogen only). ``model="ppt_exact"``: the exact static rate times the
    nonadiabatic PPT factor K(γ) = w_PPT(E_env, ω)/w_PPT(E_env, 0) at the local envelope E_env(t) (from the analytic
    signal; w_PPT is :func:`ppt_rate` with its default channel sum, taken from the next integer threshold), which
    restores multiphoton ionization at γ ≳ 1 (hydrogen only). ``model="adk_p"``: the ADK static rate of a
    closed p shell (noble gases), summed over m = 0, ±1 and over the two electrons of each orbital
    (:func:`p_state_static_rate`); ``model="ppt_p"``: the same times K(γ). ``"adk_p1"`` and ``"ppt_p1"`` count one
    electron per orbital. ``model="calibrated:<name>"``: a base rate times the correction K(F_env) of the calibration
    map ``<name>`` (:mod:`strong_field.calibration`), valid in the map's domain."""
    from scipy.signal import hilbert

    if model.startswith("calibrated:"):          # a calibration map (strong_field.calibration)
        from .calibration import calibrated_rate
        return calibrated_rate(E_t, model.split(":", 1)[1], omega)
    e = np.asarray(E_t, float)
    ip = float(ionization_potential)
    kappa = np.sqrt(2 * ip)
    F = np.maximum(np.abs(e), 1e-12)
    base = 4 * kappa**5 / F * np.exp(-2 * kappa**3 / (3 * F))
    if model == "adk":
        return base
    if model in ("adk_p", "ppt_p", "adk_p1", "ppt_p1"):
        # p-state valence shell of a neutral atom (argon, krypton, xenon): the ADK static rate with the effective
        # principal quantum number n* = 1/kappa, l* = n* - 1, summed over m = 0, +1, -1; "ppt_p" adds the
        # nonadiabatic PPT factor K(gamma) of a level of the same binding energy at the local envelope
        base = p_state_static_rate(F, ip, electrons_per_orbital=1.0 if model.endswith("1") else 2.0)
        if model in ("adk_p", "adk_p1"):
            return base
        env = np.abs(hilbert(e)) if e.size > 8 else F
        grid, k = _ppt_factor_table(float(omega), ip)
        return base * np.exp(np.interp(np.log(np.clip(env, grid[0], grid[-1])), np.log(grid), np.log(k)))
    if abs(ip - 0.5) > 1e-9:
        raise ValueError("the exact static rates are tabulated for hydrogen (ionization potential 0.5 a.u.)")
    base = base * hydrogen_static_correction(F)
    if model == "exact_static":
        return base
    if model != "ppt_exact":
        raise ValueError(f"unknown rate model {model!r}")
    env = np.abs(hilbert(e)) if e.size > 8 else F
    grid, k = _ppt_factor_table(float(omega), ip)
    return base * np.exp(np.interp(np.log(np.clip(env, grid[0], grid[-1])), np.log(grid), np.log(k)))


_PPT_FACTOR_CACHE: dict = {}


def _ppt_factor_table(omega: float, ip: float):
    key = (round(omega, 12), round(ip, 12))
    if key in _PPT_FACTOR_CACHE:
        return _PPT_FACTOR_CACHE[key]
    grid = np.geomspace(1e-3, 1.0, 400)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        k = np.array([float(np.ravel(ppt_rate(g, omega, ip))[0] / np.ravel(ppt_rate(g, 1e-5, ip))[0]) for g in grid])
    k = np.where(np.isfinite(k) & (k > 0), k, 1.0)
    _PPT_FACTOR_CACHE[key] = (grid, k)
    return grid, k

def p_state_static_rate(F, ionization_potential: float, charge: float = 1.0, electrons_per_orbital: float = 2.0) -> np.ndarray:
    """ADK static ionization rate of a p (l = 1) valence shell, summed over m = 0, +1, -1 (a.u.): w = sum_m C^2_{n*l*}
    f(1, m) Ip (2 kappa^3 / F)^(2 n* - |m| - 1) exp(-2 kappa^3 / 3F), with n* = Z / kappa, l* = n* - 1, C^2 = 2^(2 n*) /
    [n* Gamma(n* + l* + 1) Gamma(n* - l*)] and the ADK angular factor f(l, m) = (2l + 1)(l + |m|)! / [2^|m| |m|! (l -
    |m|)!], so f(1, 0) = f(1, +-1) = 3 (the m = +-1 components are suppressed by the extra factor F / 2 kappa^3, not by
    f). ``electrons_per_orbital`` counts the equivalent electrons of each spatial orbital that can be removed (2 for a
    closed p^6 shell, independent-electron picture; 1 gives the rate per orbital often quoted for ADK). This is
    :func:`strong_field.shells.shell_static_rate` for l = 1; taking f(1, +-1) as 3/2 would underestimate the m = +-1
    components by a factor of two (the closed-shell rate of argon by about 4 % near saturation)."""
    from .shells import shell_static_rate
    e = float(electrons_per_orbital)
    return shell_static_rate(F, ionization_potential, 1, charge=charge, occupation={0: e, 1: e, -1: e})
