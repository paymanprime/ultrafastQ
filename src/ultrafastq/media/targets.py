# SPDX-License-Identifier: MIT
"""Interaction media: a unified abstraction over strong-field targets.

Every medium exposes the same interface — ``spectrum(E0, omega, **kw)``
returning ``(harmonics, spectral_intensity)`` for a single field amplitude,
plus an optional time-domain ``current(t, E_t)`` — so any medium composes
with any driver through the ensemble machinery.

Included media
--------------
``GasJet``
    Dilute atomic gas: the Lewenstein SFA model.  Cutoff scales as
    ``Ip + 3.17 Up ∝ E₀²`` (quadratic in field).
``BlochSolid``
    Tight-binding crystalline solid dominated by intraband Bloch currents
    (Ghimire et al. 2011 phenomenology).  Cutoff scales *linearly* in field
    — the hallmark distinguishing solid HHG from gas HHG, and an analytic
    anchor in the test suite.
``SemiconductorMedium``
    Two-band solid combining an intraband Bloch current with an interband
    polarization channel gated by Zener tunneling across the gap.
``MottInsulator``
    Minimal strongly correlated medium: harmonic generation from
    doublon–holon pair production above a dielectric-breakdown threshold
    field (Oka–Aoki-type Landau–Zener rate), the toy picture behind HHG in
    Mott insulators (Silva et al. 2018; Murakami et al.).

What a spectrum is
------------------
The media do not share one spectral quantity, so every response names its
own under the key ``"convention"`` (:data:`SPECTRUM_CONVENTIONS`): the gas
jet and the TDSE atoms return ``|FT of the dipole acceleration|²``; the
Bloch solid, the two-band semiconductor and the Mott insulator of this
module, the Hubbard chain and the crystals of :mod:`ultrafastq.solids`
return ``|FT of dJ/dt|²``, the radiated spectrum of their current; the
multiband SBE medium, the finite chains, tabulated external currents and
the helicity spectra return ``|FT of J|²``, the spectrum of the current
itself.  The last differs from the radiated spectrum by the factor Ω²:
ratios between orders q and q′ differ by (q/q′)², and so do ends measured a
fixed number of decibels below a plateau.  ``results.Spectrum.from_run``
labels the unit of a spectrum from this key.

All quantities in atomic units.  These are compact research models built
for *scaling studies and driver-statistics comparisons*, not quantitative
material predictions — swap in your favorite SBE/DMFT solver through the
same interface when quantitative accuracy matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid

from ..semiclassical.sfa import sfa_dipole_response, sfa_dipole_response_batch, sfa_dipole_spectrum
from ..utils import intensity_wcm2_to_E0_au

#: What the ``spectrum`` of a response is; a response names its own under the key ``"convention"``.
SPECTRUM_CONVENTIONS = {
    "dipole_acceleration": "|FT of the dipole acceleration|^2: the radiated spectrum of an atom or a molecule",
    "current_derivative": "|FT of dJ/dt|^2 = |Omega J(Omega)|^2: the radiated spectrum of a current J",
    "current": "|FT of the current J|^2: Omega^2 times it is the radiated spectrum",
}


class Medium:
    """Base class for interaction media.

    Subclasses implement :meth:`spectrum`.  Two optional hooks let the
    ensemble layer (:func:`ultrafastq.experiment.run_experiment`) respect
    the physics of a real target:

    * :meth:`response` returns, in addition to the intensity spectrum, the
      complex spectral amplitude of the emitted field when the model
      provides one (needed for coherent/mean-field averaging); the default
      returns ``None`` for the amplitude.
    * :meth:`max_field_amplitude` returns the damage-threshold field (a.u.)
      or ``None``; heavy-tailed drivers are clipped to it.
    """

    name: str = "medium"
    damage_threshold_wcm2: Optional[float] = None
    #: the key of :data:`SPECTRUM_CONVENTIONS` that names what :meth:`spectrum` returns (``None``: not stated)
    spectrum_convention = None

    def spectrum(
        self, E0: float, omega: float, **kwargs
    ) -> tuple[np.ndarray, np.ndarray]:
        """Harmonic spectrum ``(orders, intensity)`` at field amplitude E0."""
        raise NotImplementedError

    def response(self, E0: float, omega: float, **kwargs) -> dict:
        """``{"harmonics", "spectrum", "amplitude", "convention"}``; amplitude may be None, and ``convention`` names
        what the spectrum is (:data:`SPECTRUM_CONVENTIONS`)."""
        h, s = self.spectrum(E0, omega, **kwargs)
        return {"harmonics": h, "spectrum": s, "amplitude": None,
                "ionization_fraction": 0.0, "convention": self.spectrum_convention}

    def max_field_amplitude(self) -> Optional[float]:
        """Damage-threshold field amplitude (a.u.) or ``None``."""
        thr = getattr(self, "damage_threshold_wcm2", None)
        if thr is None:
            return None
        return float(intensity_wcm2_to_E0_au(thr))


def _radiated_spectrum(
    t: np.ndarray, J: np.ndarray, omega: float,
    harmonic_max: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum ``|FFT[dJ/dt]|²`` on a harmonic-order axis."""
    dt = t[1] - t[0]
    dJ = np.gradient(J, dt)
    w = np.hanning(len(t))
    spec = np.abs(np.fft.rfft(dJ * w) * dt) ** 2     # dt-normalized (grid-invariant)
    freqs = np.fft.rfftfreq(len(t), dt) * 2 * np.pi / omega
    if harmonic_max is not None:
        keep = freqs <= harmonic_max
        freqs, spec = freqs[keep], spec[keep]
    return freqs, spec


@dataclass
class GasJet(Medium):
    """Dilute atomic gas jet: single-atom Lewenstein SFA response.

    Parameters
    ----------
    Ip : float
        Ionization potential (a.u.).  0.5 = hydrogen; 0.579 = argon;
        0.904 = neon.
    depletion : bool
        Ground-state depletion through the absolute ADK rate (default
        True).  Set False to recover the undepleted Lewenstein model; do
        not do this for heavy-tailed quantum drivers, whose tail nodes sit
        at intensities where the ground state is empty.
    rate_model : str
        Depletion rate: ``"adk"`` (default), or for hydrogen the exact static
        rates (``"exact_static"``) with the PPT nonadiabatic factor
        (``"ppt_exact"``).
    excursion_max : float, optional
        The windowed SFA kernel (excursion times up to this many cycles,
        ``sfa_dipole_response(excursion_max=...)``) for every response of the
        medium, so that :func:`casestudies.clamp_factor` and the ensembles of
        long pulses run windowed.  The native 3D TDSE runs certified
        the peak-envelope end within 0.1 order from 1.5 cycles at 100 and
        300 cycles; the dense-median end needs 6 and 20.  ``None``
        (default): the full kernel.
    """

    Ip: float = 0.5
    name: str = "gas jet"
    spectrum_convention = "dipole_acceleration"
    depletion: bool = True
    rate_model: str = "adk"
    excursion_max: Optional[float] = None

    def spectrum(self, E0, omega, **kwargs):
        kwargs.setdefault("depletion", self.depletion)
        return sfa_dipole_spectrum(E0, omega, self.Ip, **kwargs)

    #: the SFA's default pulse length, used by run_experiment when no n_cycles is passed
    default_n_cycles = 8.0
    #: every response of response_batch equals the single response bit for bit, whatever else is in the batch, so
    #: run_experiment may add the coherent reference to the batch of its nodes
    independent_batch = True

    def response(self, E0, omega, **kwargs):
        kwargs.setdefault("depletion", self.depletion)
        kwargs.setdefault("rate_model", self.rate_model)
        if self.excursion_max is not None:
            kwargs.setdefault("excursion_max", float(self.excursion_max))
        return self._record(sfa_dipole_response(E0, omega, self.Ip, **kwargs))

    def response_batch(self, E0s, omega, **kwargs) -> list:
        """:meth:`response` at the field amplitudes ``E0s`` (the nodes of an ensemble, on one grid), each equal to it
        bit for bit: the SFA kernels of all shots in one call, threads over the shots (``NUMBA_NUM_THREADS``)."""
        kwargs.setdefault("depletion", self.depletion)
        kwargs.setdefault("rate_model", self.rate_model)
        if self.excursion_max is not None:
            kwargs.setdefault("excursion_max", float(self.excursion_max))
        return [self._record(out) for out in sfa_dipole_response_batch(E0s, omega, self.Ip, **kwargs)]

    @staticmethod
    def _record(out: dict) -> dict:
        return {"harmonics": out["harmonics"], "spectrum": out["spectrum"],
                "amplitude": out["amplitude"],
                "ionization_fraction": out["ionization_fraction"],
                "survival_amplitude": out.get("survival_amplitude"), "cycle_emission_weights": out.get("cycle_emission_weights"),
                "dipole": out["dipole"], "t": out["t"], "field": out["field"], "convention": "dipole_acceleration"}


@dataclass
class BlochSolid(Medium):
    """Tight-binding solid: intraband Bloch-current harmonics.

    A filled-band electron driven by ``E(t)`` follows the acceleration
    theorem ``dk/dt = −E(t)`` (charge −1), i.e. ``k(t) = k₀ + A(t)`` with the
    library's vector potential ``A(t) = −∫₀ᵗ E dt'``; with dispersion
    ``ε(k) = −(Δ/2) cos(k a)`` the band velocity is
    ``v(k) = (Δ a / 2) sin(k a)`` and the electron's current
    ``J(t) = −v(k(t)) = −(Δ a / 2) sin(a A(t))`` (k₀ = 0, as
    :meth:`current` computes it) generates odd harmonics up to order
    ``≈ a E₀ / ω`` — **linear** field scaling of the cutoff (vs. quadratic
    for gases), the experimental signature of Ghimire et al. (2011).

    Parameters
    ----------
    lattice_a : float
        Lattice constant (a.u.); 8–10 typical for ZnO-like solids.
    bandwidth : float
        Band width Δ (a.u.); sets the overall current amplitude.
    damage_threshold_wcm2 : float, optional
        Single-shot damage threshold.  When set, the ensemble layer clips
        (or excludes) driver amplitudes above it — heavy-tailed drivers
        cannot exploit intensities the sample does not survive.
    """

    lattice_a: float = 8.0
    bandwidth: float = 0.15
    name: str = "bloch solid"
    spectrum_convention = "current_derivative"
    damage_threshold_wcm2: Optional[float] = None

    def current(self, t: np.ndarray, E_t: np.ndarray) -> np.ndarray:
        A = -cumulative_trapezoid(E_t, t, initial=0.0)
        return -0.5 * self.bandwidth * self.lattice_a * np.sin(
            self.lattice_a * A
        )

    def spectrum(self, E0, omega, n_cycles: float = 10.0,
                 pts_per_cycle: int = 220, field_fn=None,
                 harmonic_max: Optional[float] = None, **kwargs):
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t)
        if field_fn is not None:
            E = np.asarray(field_fn(t), dtype=float)
        else:
            E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        J = self.current(t, E)
        return _radiated_spectrum(t, J, omega, harmonic_max)

    def bloch_cutoff_order(self, E0: float, omega: float) -> float:
        """Analytic intraband cutoff estimate ``a E₀ / ω`` (harmonic order)."""
        return self.lattice_a * E0 / omega


@dataclass
class SemiconductorMedium(Medium):
    """Two-band semiconductor: intraband Bloch + Zener-gated interband channel.

    The interband polarization is modeled as a dipole oscillating at the
    (field-dressed) gap, excited at each field crest with Landau–Zener
    probability ``exp(−π E_gap² / (4 |E| v))``, ``v = Δ a / 2`` the largest
    band velocity of the Bloch channel (Δ the bandwidth, a the lattice
    constant) — enough structure to study how driver statistics gate the
    interband channel on/off.

    Parameters
    ----------
    E_gap : float
        Band gap (a.u.); 0.12 ≈ 3.3 eV (ZnO-like).
    lattice_a, bandwidth : float
        Passed to the intraband :class:`BlochSolid` channel.
    interband_strength : float
        Relative weight of the interband channel.
    """

    E_gap: float = 0.12
    lattice_a: float = 8.0
    bandwidth: float = 0.15
    interband_strength: float = 1.0
    name: str = "semiconductor"
    spectrum_convention = "current_derivative"
    damage_threshold_wcm2: Optional[float] = None

    def spectrum(self, E0, omega, n_cycles: float = 10.0,
                 pts_per_cycle: int = 220, field_fn=None,
                 harmonic_max: Optional[float] = None, **kwargs):
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t)
        if field_fn is not None:
            E = np.asarray(field_fn(t), dtype=float)
        else:
            E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)

        intra = BlochSolid(self.lattice_a, self.bandwidth)
        J = intra.current(t, E)

        # Interband: Zener injection at field extrema, gap-frequency dipole.
        vband = 0.5 * self.bandwidth * self.lattice_a
        absE = np.abs(E) + 1e-12
        zener = np.exp(-np.pi * self.E_gap**2 / (4.0 * absE * vband))
        pol = self.interband_strength * zener * np.sin(self.E_gap * t) * (
            E / absE
        )
        return _radiated_spectrum(t, J + pol, omega, harmonic_max)


@dataclass
class MottInsulator(Medium):
    """Strongly correlated medium: threshold doublon–holon harmonic emission.

    Current model ``J(t) = σ(E) E(t)`` with the dielectric-breakdown factor
    ``σ(E) = exp(−E_th / |E|)`` (Oka–Aoki Landau–Zener form), where the
    threshold field ``E_th ∝ (U − W)²`` encodes the Mott gap.  Below
    threshold the medium is transparent; above it, strongly nonlinear
    emission with a broad, weakly field-dependent plateau — the qualitative
    physics of HHG in Mott insulators.

    Parameters
    ----------
    E_threshold : float
        Breakdown threshold field (a.u.).
    """

    E_threshold: float = 0.08
    name: str = "mott insulator"
    spectrum_convention = "current_derivative"
    damage_threshold_wcm2: Optional[float] = None

    def spectrum(self, E0, omega, n_cycles: float = 10.0,
                 pts_per_cycle: int = 220, field_fn=None,
                 harmonic_max: Optional[float] = None, **kwargs):
        T = 2 * np.pi / omega
        n_t = int(n_cycles * pts_per_cycle)
        t = np.linspace(0.0, n_cycles * T, n_t)
        if field_fn is not None:
            E = np.asarray(field_fn(t), dtype=float)
        else:
            E = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
        absE = np.abs(E) + 1e-12
        J = np.exp(-self.E_threshold / absE) * E
        return _radiated_spectrum(t, J, omega, harmonic_max)

    def total_yield(self, E0: float, omega: float, **kw) -> float:
        """Integrated harmonic yield above the fundamental (orders > 2)."""
        h, s = self.spectrum(E0, omega, **kw)
        return float(np.trapezoid(s[h > 2.0], h[h > 2.0]))
