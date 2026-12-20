# SPDX-License-Identifier: MIT
"""Light-source drivers: a unified abstraction over quantum states of the
driving field.

Every driver exposes the same small interface, so any driver can be combined
with any interaction medium (:mod:`ultrafastq.media`) and any measurement
(:mod:`ultrafastq.measure`) in :func:`ultrafastq.experiment.run_experiment`:

* :meth:`Driver.amplitude_distribution` — probability distribution of the
  slowly varying field amplitude, the object consumed by the ensemble
  machinery of :mod:`ultrafastq.qhhg`.
* :meth:`Driver.photon_distribution` — photon-number statistics ``P(n)``,
  consumed by photon-counting measurement schemes (g², EMCCD, HOM).
* :meth:`Driver.gaussian_state` — Gaussian phase-space representation where
  one exists, consumed by quadrature measurements (homodyne, heterodyne,
  squeezing).
* :meth:`Driver.field_fn` — optional waveform factory (pump–probe/two-color).

Included drivers
----------------
``CoherentDriver``, ``AmplitudeSqueezedDriver``, ``PhaseSqueezedDriver``,
``BSVDriver`` (single/multimode), ``ThermalDriver``, ``PumpProbeDriver``.

The squeezed-coherent drivers implement the physics of Even Tzur et al.,
Nat. Photon. 17, 501 (2023): at fixed mean intensity, squeezing the
*amplitude* quadrature narrows the intensity distribution below shot noise,
while squeezing the *phase* quadrature anti-squeezes the amplitude and
broadens it — with directly opposite consequences for HHG cutoffs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from ..states.core import (
    GaussianState,
    coherent_pn,
    intensity_distribution,
    multimode_bsv_pn,
    squeezed_vacuum_pn,
    thermal_pn,
)


class Driver:
    """Base class for driving-field states.

    Subclasses override the methods relevant to them; the defaults raise
    informative errors so measurement schemes can report incompatibilities.
    """

    name: str = "driver"

    def phase_space(self, mean_E0: float, omega: float, *, n_cycles: float = 8.0, nbar: float = 1e12, cep: float = 0.0,
                    mode_weights=None):
        """The driver as a phase-space state (``phasespace.GaussianState`` with a ``qo_core.FieldMap``): see
        ``drivers.phase_space``.  ``nbar`` is the mean photon number of the pulse; ``mode_weights`` the Schmidt
        weights of a multimode BSV driver (equal by default)."""
        from .phase_space import driver_phase_space
        return driver_phase_space(self, mean_E0, omega, n_cycles=n_cycles, nbar=nbar, cep=cep, mode_weights=mode_weights)

    def amplitude_distribution(
        self, mean_E0: float, n_points: int = 800
    ) -> tuple[np.ndarray, np.ndarray]:
        """Distribution ``(E, P(E))`` of the slowly varying field amplitude.

        Normalized to ``∫ P dE = 1``; the mean intensity ``⟨E²⟩`` matches
        ``mean_E0²`` (shot-noise-level corrections excepted).
        """
        raise NotImplementedError(
            f"{self.name} does not define an amplitude distribution"
        )

    def photon_distribution(self, nbar: float, n_max: int) -> np.ndarray:
        """Photon-number distribution ``P(n)`` at mean photon number nbar."""
        raise NotImplementedError(
            f"{self.name} does not define photon statistics"
        )

    def gaussian_state(self, alpha: complex) -> GaussianState:
        """Gaussian phase-space representation at coherent amplitude α."""
        raise NotImplementedError(
            f"{self.name} has no Gaussian representation"
        )

    def field_fn(
        self, mean_E0: float, omega: float, t_total: float
    ) -> Optional[Callable[[np.ndarray], np.ndarray]]:
        """Optional custom waveform ``E(t)``; ``None`` = monochromatic."""
        return None

    # -- phase-space sampling (relaxes the intensity-ensemble approximations)

    def sample_amplitudes(
        self, n_shots: int, mean_E0: float,
        rng: Optional[np.random.Generator] = None, stratified: bool = True,
    ) -> np.ndarray:
        """Complex slowly varying amplitudes ``α`` (``⟨|α|²⟩ = mean_E0²``).

        See :func:`ultrafastq.drivers.ensemble_sampling.sample_amplitudes`.
        """
        from .ensemble_sampling import sample_amplitudes
        rng = np.random.default_rng(0) if rng is None else rng
        return sample_amplitudes(self, n_shots, mean_E0, rng, stratified)

    def sample_waveforms(
        self, n_shots: int, mean_E0: float, omega: float, t_total: float,
        rng: Optional[np.random.Generator] = None,
        n_modes: Optional[int] = None, envelope: str = "sin2",
        stratified: bool = True, mode_weights=None,
    ) -> list:
        """Stochastic waveform factories of the driver's Gaussian process.

        See :func:`ultrafastq.drivers.ensemble_sampling.sample_waveforms`.
        """
        from .ensemble_sampling import sample_waveforms
        rng = np.random.default_rng(0) if rng is None else rng
        return sample_waveforms(self, n_shots, mean_E0, omega, t_total, rng,
                                n_modes, envelope, stratified, mode_weights)

    def field_fn_complex(
        self, alpha: complex, mean_E0: float, omega: float, t_total: float,
        envelope: str = "sin2",
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Waveform for one complex amplitude sample: ``|α| env cos(ωt+arg α)``.

        Drivers with a classical (non-fluctuating) component override this
        so that only the quantum component follows ``α``.
        """
        from .ensemble_sampling import field_fn_from_amplitude
        return field_fn_from_amplitude(alpha, omega, t_total, envelope)


@dataclass
class CoherentDriver(Driver):
    """Classical-like laser: Poissonian statistics, delta-like intensity."""

    name: str = "coherent"

    def amplitude_distribution(self, mean_E0, n_points=800):
        E = np.linspace(0.9 * mean_E0, 1.1 * mean_E0, n_points)
        sigma = 0.005 * mean_E0
        P = np.exp(-((E - mean_E0) ** 2) / (2 * sigma**2))
        return E, P / np.trapezoid(P, E)

    def photon_distribution(self, nbar, n_max):
        return coherent_pn(np.sqrt(nbar), n_max)

    def gaussian_state(self, alpha):
        return GaussianState.coherent(alpha)


@dataclass
class _SqueezedCoherentDriver(Driver):
    """Displaced squeezed state with squeezing along a chosen quadrature.

    Parameters
    ----------
    r : float
        Squeezing parameter.
    nbar : float
        Mean photon number of the bright carrier (sets the shot-noise
        scale of the *relative* amplitude fluctuations,
        ``σ_E/E₀ = e^{∓r} / (2√nbar)``).
    """

    r: float = 0.5
    nbar: float = 1.0e4
    _sign: int = -1  # -1: amplitude squeezed; +1: amplitude anti-squeezed

    def amplitude_distribution(self, mean_E0, n_points=800):
        # relative amplitude noise: e^{∓r}/(2√nbar); ∓ = amplitude/phase sq.
        rel = np.exp(self._sign * self.r) / (2.0 * np.sqrt(self.nbar))
        sigma = max(rel * mean_E0, 1e-9 * mean_E0)
        lo = max(mean_E0 - 8 * sigma, 0.0)
        hi = mean_E0 + 8 * sigma
        E = np.linspace(lo, hi, n_points)
        P = np.exp(-((E - mean_E0) ** 2) / (2 * sigma**2))
        return E, P / np.trapezoid(P, E)

    def gaussian_state(self, alpha):
        # squeeze along the amplitude direction of α (phi = arg α) for
        # amplitude squeezing; perpendicular for phase squeezing.
        phi = np.angle(alpha) if alpha != 0 else 0.0
        if self._sign > 0:  # phase squeezed: amplitude quadrature stretched
            phi += np.pi / 2.0
        st = GaussianState.squeezed_vacuum(self.r, phi=phi)
        return st.displaced(alpha)


@dataclass
class AmplitudeSqueezedDriver(_SqueezedCoherentDriver):
    """Bright beam with sub-shot-noise intensity fluctuations."""

    name: str = "amplitude-squeezed"
    _sign: int = -1


@dataclass
class PhaseSqueezedDriver(_SqueezedCoherentDriver):
    """Bright beam with anti-squeezed (super-shot-noise) intensity noise."""

    name: str = "phase-squeezed"
    _sign: int = +1


def _is_integral(x: float) -> bool:
    return abs(float(x) - round(float(x))) < 1e-9


def temporal_mode_layout(driver, n_modes: Optional[float] = None, mode_weights=None) -> tuple:
    """``(M, weights)``: the integer number of temporal modes and the normalized Schmidt weights (None for equal
    weights) of a representation of ``driver`` by orthonormal temporal modes (stochastic waveforms, phase-space states,
    trajectory-level estimators).

    The intensity law of a BSV driver is defined for a fractional mode number ``M`` (a gamma law of shape ``M/2``, or
    ``M`` for one arm of a twin beam), a field of ``M`` temporal modes is not.  The count is ``n_modes`` when given;
    else the length of ``mode_weights``, or of the Schmidt weights the driver carries (``schmidt_weights``, set by
    :func:`ultrafastq.bsv_source.driver_from_source`), when the driver's mode number is fractional; else the driver's
    mode number.  A fractional mode number without weights is refused, and weights for a fractional driver must have
    its mode number as their participation number ``1/Σλ²`` (within 1 %).  """
    m = float(getattr(driver, "n_modes", 1))
    own = getattr(driver, "schmidt_weights", None)
    from_driver = mode_weights is None and n_modes is None and own is not None
    if from_driver:
        mode_weights = own
    w = None
    if mode_weights is not None:
        w = np.asarray(mode_weights, float).reshape(-1)
        if w.size == 0 or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("mode_weights must be non-negative numbers with a positive sum")
        w = w / w.sum()
    if n_modes is not None:
        if not (_is_integral(n_modes) and float(n_modes) >= 1):
            raise ValueError(f"n_modes = {n_modes!r} must be a positive integer number of temporal modes")
        return int(round(float(n_modes))), w
    if w is not None and (from_driver or not _is_integral(m)):
        pn = float(1.0 / np.sum(w**2))
        if abs(pn / m - 1.0) > 0.01:
            raise ValueError(f"the mode weights have the participation number {pn:.4g}, the driver the mode number {m:.4g}")
        return int(w.size), w
    if _is_integral(m):
        return int(round(m)), w
    raise ValueError(
        f"{getattr(driver, 'name', type(driver).__name__)}: the mode number {m:g} is not an integer. Its intensity law is "
        f"defined (a gamma law), a field of {m:g} temporal modes is not: pass mode_weights (Schmidt weights whose "
        "participation number 1/sum(w^2) is the mode number, for example gain_dependent_modes(...)['schmidt_weights'][-1]), "
        "an integer n_modes, or a driver from bsv_source.driver_from_source, which carries its Schmidt weights")


@dataclass
class BSVDriver(Driver):
    """Bright squeezed vacuum with ``n_modes`` Schmidt modes.

    ``n_modes = 1`` gives the superbunched (g² = 3) heavy-tailed driver of
    the Rasputnyi et al. (2024) HHG experiment; large ``n_modes``
    approaches Poissonian statistics.  ``statistics`` selects degenerate
    single-beam BSV (real mode coefficients along the anti-squeezed
    quadrature; intensity gamma law with ``k = n_modes/2``) or one arm of a
    twin beam (thermal per mode, ``k = n_modes``) for the waveform and
    complex-amplitude samplers.

    ``n_modes`` may be fractional (an effective mode number, for example
    the participation number of a source with unequal Schmidt weights from
    :func:`ultrafastq.bsv_source.driver_from_source`): the intensity law,
    the photon-number law and ``g² = 1 + 2/n_modes`` take it as it is.
    Representations by an integer number of temporal modes need Schmidt
    weights for it (:func:`temporal_mode_layout`).  """

    n_modes: float = 1
    name: str = "bsv"
    statistics: str = "degenerate"   # "degenerate" (single beam, k = M/2) | "twin_beam" (one arm, k = M)

    @property
    def degenerate_modes(self) -> float:
        """The mode number of the degenerate BSV with the same intensity law: ``n_modes``, or twice it for one arm of
        a twin beam (``M`` thermal modes have the Gamma shape ``k = M``, that of ``2M`` degenerate modes), as a float."""
        m = float(self.n_modes)
        if not m > 0:
            raise ValueError(f"n_modes must be positive, not {self.n_modes!r}")
        return m if self.statistics == "degenerate" else 2.0 * m

    def amplitude_distribution(self, mean_E0, n_points=800):
        # the intensity law of the statistics
        I, PI = intensity_distribution(
            "bsv", mean_E0**2, n_modes=self.degenerate_modes,
            n_points=max(n_points, 2000), i_max_factor=12.0,
        )
        # transform P(I) → P(E): E = √I, P_E = P_I(E²)·2E. The point E = 0 stays on the grid: P_E is finite there, zero
        # for two or more modes and 2/√(πθ) for one (the I = 0 point of P_I is singular, so it is taken from E[1] by P_E
        # ∝ exp(−E²/θ), θ = 2Ī). Dropping it lost the mass below the first grid point (0.6 % for two modes, 0.2 % for
        # one) and the renormalization put it everywhere else: ⟨I⟩ was 0.6 % high and the
        # g2 of the law 0.6 % low.
        E = np.sqrt(I)
        PE = PI * 2.0 * E
        k = self.degenerate_modes / 2.0
        if k == 0.5:
            PE[0] = PE[1] * np.exp(k * E[1] ** 2 / mean_E0**2)
        return E, PE / np.trapezoid(PE, E)

    def photon_distribution(self, nbar, n_max):
        if self.statistics == "twin_beam":            # one arm of a twin beam: M thermal modes
            return thermal_pn(nbar, n_max) if self.n_modes == 1 else multimode_bsv_pn(nbar, 2 * self.n_modes, n_max)
        if self.n_modes == 1:
            r = np.arcsinh(np.sqrt(nbar))
            return squeezed_vacuum_pn(r, n_max)
        return multimode_bsv_pn(nbar, self.n_modes, n_max)

    def gaussian_state(self, alpha=0.0 + 0.0j):
        """The single-mode Gaussian state with ``⟨n⟩ = |α|²`` (``r = 1`` when ``α = 0``): squeezed vacuum for degenerate
        BSV, the thermal arm ``cov = (⟨n⟩ + 1/2) 𝟙`` (the reduced state of a two-mode squeezed vacuum, g² = 2) for one
        arm of a twin beam."""
        if self.n_modes != 1:
            raise NotImplementedError(
                "Gaussian representation only for single-mode BSV"
            )
        r = float(np.arcsinh(np.sqrt(abs(alpha) ** 2))) if alpha else 0.0
        r = r if r > 0 else 1.0
        if self.statistics == "twin_beam":
            return GaussianState(mean=np.zeros(2), cov=(np.sinh(r) ** 2 + 0.5) * np.eye(2))
        # For degenerate BSV the state *is* squeezed vacuum; alpha sets ⟨n⟩ via r.
        return GaussianState.squeezed_vacuum(r)


@dataclass
class ThermalDriver(Driver):
    """Chaotic light: Bose-Einstein statistics, exponential intensity."""

    name: str = "thermal"

    def amplitude_distribution(self, mean_E0, n_points=800):
        I, PI = intensity_distribution(
            "thermal", mean_E0**2, n_points=max(n_points, 2000),
            i_max_factor=12.0,
        )
        # P_E = P_I(E²)·2E vanishes at E = 0, which stays on the grid
        E = np.sqrt(I)
        PE = PI * 2.0 * E
        return E, PE / np.trapezoid(PE, E)

    def photon_distribution(self, nbar, n_max):
        return thermal_pn(nbar, n_max)

    def gaussian_state(self, alpha=0.0 + 0.0j):
        nbar = abs(alpha) ** 2
        return GaussianState(
            mean=np.zeros(2), cov=(nbar + 0.5) * np.eye(2)
        )


@dataclass
class PumpProbeDriver(Driver):
    """Two-color / pump–probe composite waveform driver.

    The total field is
    ``E(t) = E₀ [f₁(t) cos(ω t) + ratio · f₂(t − delay) cos(q ω t + φ)]``
    with sin² sub-envelopes.  Amplitude statistics follow the ``base``
    driver (default coherent), so quantum statistics and multi-color
    waveforms compose: e.g. a BSV pump with a coherent probe field shape.

    Parameters
    ----------
    ratio : float
        Probe/pump field-amplitude ratio.
    harmonic_of_pump : float
        Probe carrier frequency in units of the pump frequency (2.0 = the
        classic ω–2ω symmetry-breaking configuration).
    delay_cycles : float
        Probe envelope delay in pump optical cycles.
    rel_phase : float
        Carrier-envelope-relative phase of the probe (radians).
    base : Driver
        Driver supplying the amplitude statistics (default coherent).
    """

    ratio: float = 0.1
    harmonic_of_pump: float = 2.0
    delay_cycles: float = 0.0
    rel_phase: float = 0.0
    base: Optional[Driver] = None
    name: str = "pump-probe"

    def __post_init__(self):
        if self.base is None:
            self.base = CoherentDriver()

    def amplitude_distribution(self, mean_E0, n_points=800):
        return self.base.amplitude_distribution(mean_E0, n_points)

    def photon_distribution(self, nbar, n_max):
        return self.base.photon_distribution(nbar, n_max)

    def field_fn(self, mean_E0, omega, t_total):
        T = 2 * np.pi / omega
        delay = self.delay_cycles * T
        q, ratio, phi = self.harmonic_of_pump, self.ratio, self.rel_phase

        def fn(t):
            env1 = np.sin(np.pi * np.clip(t / t_total, 0, 1)) ** 2
            t2 = t - delay
            env2 = np.where(
                (t2 >= 0) & (t2 <= t_total),
                np.sin(np.pi * np.clip(t2 / t_total, 0, 1)) ** 2,
                0.0,
            )
            return mean_E0 * (
                env1 * np.cos(omega * t)
                + ratio * env2 * np.cos(q * omega * t + phi)
            )

        return fn

    def field_fn_complex(self, alpha, mean_E0, omega, t_total, envelope="sin2"):
        """Pump follows the sampled amplitude (modulus *and* phase); the
        probe is a classical field of fixed amplitude ``ratio·mean_E0`` and
        fixed phase — the two-color relative phase therefore fluctuates
        with the pump's quantum phase, which the intensity ensemble cannot
        represent."""
        T = 2 * np.pi / omega
        delay = self.delay_cycles * T
        q, ratio, phi = self.harmonic_of_pump, self.ratio, self.rel_phase
        mod, ph = abs(alpha), float(np.angle(alpha))

        def fn(t):
            env1 = np.sin(np.pi * np.clip(t / t_total, 0, 1)) ** 2
            t2 = t - delay
            env2 = np.where(
                (t2 >= 0) & (t2 <= t_total),
                np.sin(np.pi * np.clip(t2 / t_total, 0, 1)) ** 2,
                0.0,
            )
            return (mod * env1 * np.cos(omega * t + ph)
                    + mean_E0 * ratio * env2 * np.cos(q * omega * t + phi))
        return fn

    def sample_amplitudes(self, n_shots, mean_E0, rng=None, stratified=True):
        return self.base.sample_amplitudes(n_shots, mean_E0, rng, stratified)

    def sample_waveforms(self, n_shots, mean_E0, omega, t_total, rng=None, n_modes=None, envelope="sin2",
                         stratified=True, mode_weights=None):
        """The stochastic waveforms of the ``base`` driver's statistics. Like the base's, they carry the first colour
        only: the classical probe enters through :meth:`field_fn` and :meth:`field_fn_complex`."""
        return self.base.sample_waveforms(n_shots, mean_E0, omega, t_total, rng, n_modes, envelope, stratified,
                                          mode_weights)


class HeavyTailDriver(Driver):
    """Driver with a power-law intensity law ``P(N) ∝ N^(−β)`` — bright
    squeezed vacuum after a further nonlinearity (Manceau *et al.*, Phys.
    Rev. Lett. 123, 123606 (2019)).

    Because the mean of the untruncated law is undefined for ``β ≤ 2``, the
    driver is normalized to its **median** intensity rather than its mean:
    ``mean_E0`` passed to the ensemble routines is read as the median field
    amplitude.  ``moments_finite`` is False in that regime, which the node
    machinery consults: quadrature over intensity nodes is refused and the
    distribution must be sampled explicitly instead."""

    def __init__(self, exponent: float = 1.31, dynamic_range: float = 1e6):
        from ..bsv_source.heavy_tail import moment_existence
        self.exponent = float(exponent)
        self.dynamic_range = float(dynamic_range)
        self.heavy_tail = True
        self.moments_finite = bool(moment_existence(self.exponent, 1)["exists"] and moment_existence(self.exponent, 2)["exists"])
        self.name = f"heavy-tail (beta={self.exponent:g})"

    def amplitude_distribution(self, mean_E0: float, n_points: int = 800):
        """Field-amplitude density of the power law, normalized so that the
        median amplitude is ``mean_E0``.  ``P(E) ∝ E^(1−2β)`` since
        ``N ∝ E²``."""
        b = self.exponent
        lo = mean_E0 / np.sqrt(self.dynamic_range)
        hi = mean_E0 * np.sqrt(self.dynamic_range)
        E = np.geomspace(lo, hi, int(n_points))
        P = E ** (1.0 - 2.0 * b)
        P = P / np.trapezoid(P, E)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(E))])
        med = float(np.interp(0.5, cdf / cdf[-1], E))
        E = E * (mean_E0 / med)
        P = E ** (1.0 - 2.0 * b)
        return E, P / np.trapezoid(P, E)

    def field_fn(self, E0: float, omega: float, t_total: float):
        """Single-color driver: the medium's default (sin²-enveloped) waveform,
        like every other single-color driver."""
        return None
