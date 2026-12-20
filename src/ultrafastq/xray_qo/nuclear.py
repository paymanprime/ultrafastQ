# SPDX-License-Identifier: MIT
"""XUV/X-ray and nuclear quantum optics.

* :func:`fel_photon_statistics` — SASE vs seeded free-electron-laser
  statistics: SASE radiation is chaotic (thermal-like, g⁽²⁾ → 2 single-mode,
  approaching Poissonian with many longitudinal modes via the M-mode
  negative-binomial compounding), while seeded FELs approach coherent
  statistics (g⁽²⁾ → 1).
* :func:`xray_spdc_rates` — X-ray parametric down-conversion: pair rates
  from the (tiny) conversion efficiency (10⁻¹¹–10⁻¹⁴ per pump photon),
  energy conservation ω_s + ω_i = ω_p, and the two-mode-squeezed output
  of each of its mode pairs.
* :class:`NuclearCavity` — Heeg–Evers-type thin-film nuclear cavity QED:
  N Mössbauer nuclei in a lossy cavity mode produce, after adiabatic
  elimination, an effective two-level ensemble with **collective Lamb
  shift** ``δ_CLS = N g² Δ_c/(Δ_c² + κ²/4)`` and **superradiant decay**
  ``Γ_SR = N g² κ/(Δ_c² + κ²/4)`` — linear-in-N collective enhancement, the
  single-nucleus limit recovering the natural linewidth.  The full
  QuTiP master equation (`nuclear cavity mesolve`) is provided for
  small N, cross-validated against the analytic formulas.

References: Heeg & Evers, PRA 88, 043828 (2013); Lentrodt et al., PRR 2,
023396 (2020); Röhlsberger et al., Science 328, 1248 (2010) (collective
Lamb shift observation).
"""

from __future__ import annotations

import numpy as np

from ..states.core import coherent_pn, g2_from_pn, thermal_pn

# ---------------------------------------------------------------------------
# FEL photon statistics
# ---------------------------------------------------------------------------

def _fel_pn(mode: str, mean_photons: float, n_longitudinal_modes: int, n_max: int) -> tuple[np.ndarray, float]:
    """The FEL photon-number law on 0..n_max and its g2 in theory."""
    if mode == "sase":
        if n_longitudinal_modes == 1:
            pn = thermal_pn(mean_photons, n_max)
        else:
            # M-mode chaotic light: negative binomial with M cells (k = M,
            # not M/2 — chaotic modes populate all Fock states)
            from scipy.special import gammaln

            n = np.arange(n_max + 1)
            k = float(n_longitudinal_modes)
            q = mean_photons / (mean_photons + k)
            logp = (
                gammaln(n + k) - gammaln(n + 1) - gammaln(k)
                + n * np.log(q) + k * np.log(1 - q)
            )
            pn = np.exp(logp)
        return pn, 1.0 + 1.0 / n_longitudinal_modes
    if mode == "seeded":
        return coherent_pn(np.sqrt(mean_photons), n_max), 1.0
    raise ValueError(f"unknown FEL mode: {mode!r}")


#: the probability a cutoff may leave out before fel_photon_statistics refuses it
FEL_TRUNCATION = 1e-6


def fel_photon_statistics(
    mode: str,
    mean_photons: float,
    n_longitudinal_modes: int = 1,
    n_max: int = 400,
) -> dict:
    """Photon statistics of FEL radiation: SASE (chaotic) vs seeded.

    SASE starts from shot noise → chaotic light: single-mode g⁽²⁾ = 2,
    multi-mode M-fold compounding (negative binomial with M cells) pulls
    g⁽²⁾ → 1 + 1/M.  Seeded FELs inherit the seed's coherence → g⁽²⁾ → 1.

    Parameters
    ----------
    mode : {"sase", "seeded"}
    mean_photons : float
        Mean photon number in the analyzed window.
    n_longitudinal_modes : int
        Longitudinal mode count M for SASE.
    n_max : int
        Distribution cutoff. A cutoff that leaves out more than 10⁻⁶ of the
        probability is refused (``ValueError``, naming the cutoff that is
        needed): the g⁽²⁾ of a truncated law is not the source's.

    Returns
    -------
    dict
        ``"pn"``, ``"g2"``, ``"g2_theory"`` (= 1 + 1/M for SASE, 1 for
        seeded).
    """
    pn, g2_th = _fel_pn(mode, mean_photons, n_longitudinal_modes, n_max)
    kept = float(np.sum(pn))
    if not kept >= 1.0 - FEL_TRUNCATION:
        need = _fel_cutoff(mode, mean_photons, n_longitudinal_modes, n_max)
        raise ValueError(
            f"n_max = {n_max} leaves out {1.0 - kept:.2g} of the probability of this {mode} FEL law (mean "
            f"{mean_photons:g} photons): its g2 would be that of a truncated law. Pass n_max >= {need}.")
    return {"pn": pn, "g2": g2_from_pn(pn), "g2_theory": g2_th}


def _fel_cutoff(mode: str, mean_photons: float, n_longitudinal_modes: int, n_max: int) -> int:
    """The least cutoff that keeps all but 10⁻⁶ of the FEL law's probability."""
    m = max(2 * int(n_max), int(mean_photons + 12.0 * np.sqrt(mean_photons + mean_photons**2 / n_longitudinal_modes)) + 20)
    for _ in range(40):
        pn, _ = _fel_pn(mode, mean_photons, n_longitudinal_modes, m)
        cdf = np.cumsum(pn)
        if cdf[-1] >= 1.0 - FEL_TRUNCATION / 10:
            return int(np.argmax(cdf >= 1.0 - FEL_TRUNCATION))
        m *= 2
    return m


# ---------------------------------------------------------------------------
# X-ray parametric down-conversion
# ---------------------------------------------------------------------------

def xray_spdc_rates(
    pump_photons_per_pulse: float,
    conversion_efficiency: float = 1e-12,
    pump_energy_kev: float = 15.0,
    signal_fraction: float = 0.5,
    *,
    mode_pairs: float | None = None,
) -> dict:
    """X-ray SPDC pair rates and energy partition.

    With per-photon conversion efficiency ~10⁻¹¹–10⁻¹⁴ (diamond/Si at
    10–20 keV), the pair number is ``η N_pump``; energy conservation
    fixes ``E_s + E_i = E_p``.  The pairs are spread over K pairs of
    signal and idler modes (``mode_pairs``), each a two-mode squeezed
    vacuum of parameter r with ``K sinh² r = η N_pump``:
    ``r = asinh √(η N_pump/K)`` grows with the pump's photons per mode
    pair, N_pump/K.  Without ``mode_pairs`` the function takes one mode
    pair per pump photon (K = N_pump, a pump of one photon per mode), for
    which r ≈ √η whatever the pump — deeply in the spontaneous (biphoton)
    regime.

    Returns
    -------
    dict
        ``"pairs_per_pulse"``, ``"signal_energy_kev"``,
        ``"idler_energy_kev"``, ``"mode_pairs"`` (K),
        ``"pairs_per_mode_pair"`` (sinh² r = η N_pump/K),
        ``"squeeze_parameter"`` (r), and ``"g2_cross_estimate"``, the
        signal–idler cross-correlation of the two beams for
        background-free pairs, ``1 + 1/K + 1/(η N_pump)``: 2 + 1/N for a
        single mode pair, and 1 + 1/N in the limit of many modes, which a
        real source is in (enormous for spontaneous X-ray SPDC).
    """
    if not 0 < signal_fraction < 1:
        raise ValueError("signal_fraction must be in (0, 1)")
    pairs = conversion_efficiency * pump_photons_per_pulse
    k = float(pump_photons_per_pulse) if mode_pairs is None else float(mode_pairs)
    if not k > 0:
        raise ValueError(f"mode_pairs must be positive, got {k}")
    Es = signal_fraction * pump_energy_kev
    Ei = pump_energy_kev - Es
    per_mode = pairs / k
    r = float(np.arcsinh(np.sqrt(per_mode)))
    g2x = 1.0 + 1.0 / k + 1.0 / max(pairs, 1e-300)
    return {
        "pairs_per_pulse": float(pairs),
        "signal_energy_kev": float(Es),
        "idler_energy_kev": float(Ei),
        "mode_pairs": k,
        "pairs_per_mode_pair": float(per_mode),
        "squeeze_parameter": r,
        "g2_cross_estimate": float(g2x),
    }


# ---------------------------------------------------------------------------
# Nuclear cavity QED (Heeg–Evers)
# ---------------------------------------------------------------------------

class NuclearCavity:
    """Thin-film cavity with N Mössbauer nuclei: collective QED observables.

    After adiabatically eliminating a detuned lossy cavity mode (detuning
    Δ_c, linewidth κ, per-nucleus coupling g), the identical two-level
    nuclei (natural linewidth γ) acquire collective corrections:

    * collective Lamb shift ``δ_CLS = N g² Δ_c / (Δ_c² + κ²/4)``,
    * superradiant broadening ``Γ_SR = N g² κ / (Δ_c² + κ²/4)``,

    (κ the energy decay rate)

    so the reflection-spectrum line sits at ω₀ + δ_CLS with width
    γ + Γ_SR — linear in N, recovering the natural linewidth for N = 1,
    g → 0.  :meth:`mesolve_decay` runs the master equation of the
    collective excitation and the mode in QuTiP for cross-validation.

    Sign convention: Δ_c = ω_nuclear − ω_mode, the nuclear transition
    minus the mode (``delta_c``; the mode sits at −Δ_c in the frame of
    the nuclear transition, as in
    :func:`ultrafastq.xray_qo.nuclear_cavity_generator`).  A mode below
    the nuclear transition (Δ_c > 0) pushes the collective line up,
    δ_CLS > 0.  :func:`ultrafastq.xray_qo.nuclear_eit_spectrum` names the
    opposite difference, ``cavity_detuning`` = ω_mode − ω_nuclear = −Δ_c.

    Parameters
    ----------
    n_nuclei : int
    g : float
        Per-nucleus cavity coupling (units of γ).
    kappa : float
        Cavity linewidth (units of γ). The cavity is eliminated adiabatically, which needs κ ≫ g√N, the
        collective coupling of the single excitation (then Γ_SR = 4Ng²/κ ≪ κ); the capability registry asks
        κ/(g√N) ≥ 10.
    delta_c : float
        Δ_c = ω_nuclear − ω_mode, the nuclear transition minus the cavity mode (units of γ).
    gamma : float
        Natural nuclear linewidth (sets the unit; default 1).
    """

    def __init__(self, n_nuclei: int = 1, g: float = 0.5, kappa: float = 50.0,
                 delta_c: float = 0.0, gamma: float = 1.0):
        if n_nuclei < 1:
            raise ValueError("n_nuclei >= 1")
        self.N = int(n_nuclei)
        self.g = float(g)
        self.kappa = float(kappa)
        self.delta_c = float(delta_c)
        self.gamma = float(gamma)

    @property
    def collective_lamb_shift(self) -> float:
        """δ_CLS = N g² Δ_c / (Δ_c² + κ²/4), with Δ_c = ω_nuclear − ω_mode.

        The κ²/4 uses the energy-decay convention (Lindblad √κ a).  The
        formula, with its sign, is verified against the eigenvalue of the
        single-excitation model (:func:`ultrafastq.xray_qo.collective_lamb_shift`)
        and against the line position of the master equation
        (``fitted_shift`` of :meth:`mesolve_decay`).
        """
        return (self.N * self.g**2 * self.delta_c
                / (self.delta_c**2 + self.kappa**2 / 4.0))

    @property
    def superradiant_rate(self) -> float:
        """Γ_SR = N g² κ / (Δ_c² + κ²/4) (= 4Ng²/κ at resonance)."""
        return (self.N * self.g**2 * self.kappa
                / (self.delta_c**2 + self.kappa**2 / 4.0))

    @property
    def total_linewidth(self) -> float:
        """γ + Γ_SR (single-nucleus g → 0 limit: the natural linewidth)."""
        return self.gamma + self.superradiant_rate

    @property
    def adiabatic_ratio(self) -> float:
        """κ/(g√N), which the adiabatic elimination of the cavity needs large: the capability registry asks for at least
        10; infinite without coupling."""
        c = self.g * np.sqrt(self.N)
        return float("inf") if c == 0.0 else self.kappa / c

    def reflection_spectrum(self, detunings: np.ndarray) -> np.ndarray:
        """Lorentzian collective line at δ_CLS with width γ + Γ_SR (norm. 1)."""
        hw = self.total_linewidth / 2.0
        return hw**2 / ((detunings - self.collective_lamb_shift) ** 2 + hw**2)

    def mesolve_decay(self, t_final: float = 5.0, n_t: int = 300) -> dict:
        """Full master equation for the symmetric (Dicke) excitation decay.

        One shared excitation among N nuclei coupled to the lossy cavity,
        in the frame of the nuclear transition: the mode sits at −Δ_c
        (Δ_c = ω_nuclear − ω_mode, the class's convention).  For κ ≫ √N g
        the excited population decays at γ + Γ_SR, and the coherence of
        the collective excitation with the ground state oscillates at the
        collective Lamb shift δ_CLS — the cross-validation of the analytic
        elimination, in size and in sign.

        Returns
        -------
        dict
            ``"times"``, ``"excited_population"``, ``"fitted_rate"`` (the
            decay rate of the population prepared in the excited state)
            and ``"fitted_shift"`` (the frequency of the coherence
            ⟨σ₋⟩ ∝ e^{−i δ t} prepared in an equal superposition of the
            ground and the excited state: the line's shift from the
            nuclear transition).
        """
        from ..qutip_bridge.core import _require_qutip

        _require_qutip()
        import qutip as qt

        n_cav = 3
        # symmetric two-level collective spin: |G⟩, |E⟩ with √N-enhanced
        # coupling to the cavity
        sm = qt.tensor(qt.destroy(2), qt.qeye(n_cav))
        a = qt.tensor(qt.qeye(2), qt.destroy(n_cav))
        H = -self.delta_c * a.dag() * a + np.sqrt(self.N) * self.g * (
            sm.dag() * a + sm * a.dag()
        )
        c_ops = [np.sqrt(self.kappa) * a, np.sqrt(self.gamma) * sm]
        psi0 = qt.tensor(qt.basis(2, 1), qt.basis(n_cav, 0))
        times = np.linspace(0.0, t_final, n_t)
        res = qt.mesolve(H, psi0, times, c_ops=c_ops, e_ops=[sm.dag() * sm])
        pe = np.array(np.real(res.expect[0]))
        # fit decay rate over the early exponential window
        m = pe > pe[0] * 0.05
        rate = -np.polyfit(times[m], np.log(np.clip(pe[m], 1e-30, None)), 1)[0]
        # the line's position: the phase of the coherence of an equal superposition of |G> and |E>
        plus = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
        coh = np.asarray(qt.mesolve(H, qt.tensor(plus, qt.basis(n_cav, 0)), times, c_ops=c_ops, e_ops=[sm]).expect[0])
        shift = -np.polyfit(times[m], np.unwrap(np.angle(coh[m])), 1)[0]
        return {"times": times, "excited_population": pe,
                "fitted_rate": float(rate), "fitted_shift": float(shift)}
