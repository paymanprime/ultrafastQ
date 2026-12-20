# SPDX-License-Identifier: MIT
"""Adapters from the library's electron models to the ``ResponseModel`` protocol.

* :class:`MediumResponse` wraps any medium with ``response(E0, omega, field_fn=..., n_cycles=..., pts_per_cycle=...)``:
  ``media.GasJet`` (SFA with depletion), ``media.TDSEAtom1D``, and plugin media.  Observables:

  - ``"harmonic_amplitudes"`` — complex amplitudes at ``orders``, i * coupling * int d(t) exp(-i q w t) dt, the same
    definition as ``qhhg.fluctuation_operator`` (shape (n, n_orders));
  - ``"harmonic_intensities"`` — their squared moduli;
  - ``"spectrum"`` — the medium's spectrum on its own harmonic axis (shape (n, n_h); every field must give the same axis);
  - ``"ionization"`` — the ionization fraction, when the medium reports it.

* :class:`SFAResponse` is the same adapter for ``semiclassical.sfa.sfa_dipole_response`` called directly.
* :func:`amplitude_functional` turns a response model, a field map and an observable into F(alpha): (n, M) complex ->
  (n, n_out) real (or complex for amplitudes), the input of ``theory.expansion``.

Derivatives (``jvp``, ``hvp``) default to central differences with Richardson extrapolation along field directions
(``theory.expansion``); a model with the ``"jax"`` capability may supply exact ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .types import FieldMap, ResponseBatch

__all__ = ["MediumResponse", "SFAResponse", "QEDSemiclassicalResponse", "qed_phase_space", "qed_exact_amplitudes",
           "amplitude_functional", "sfa_positive_p_functional", "OBSERVABLES"]

OBSERVABLES = ("harmonic_amplitudes", "harmonic_intensities", "spectrum", "ionization")


@dataclass
class MediumResponse:
    medium: Any                                            # any medium with the response interface (duck-typed)
    omega: float
    n_cycles: float = 8.0
    pts_per_cycle: int = 200
    orders: Sequence[int] = ()
    coupling: float = 1.0
    medium_kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    capabilities: frozenset[str] = frozenset({"depletion"})

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"medium:{type(self.medium).__name__}"

    @property
    def t_total(self) -> float:
        return self.n_cycles * 2 * np.pi / self.omega

    def _one(self, fn: Callable[..., Any]) -> Any:
        kw = {"n_cycles": self.n_cycles, "pts_per_cycle": self.pts_per_cycle, **self.medium_kwargs, "field_fn": fn}
        e_ref = getattr(fn, "peak_amplitude", None)
        if e_ref is None:
            t = np.linspace(0.0, self.t_total, 4097)
            e_ref = float(np.max(np.abs(fn(t))))
        return self.medium.response(float(e_ref) or 1e-12, self.omega, **kw)

    def response(self, fields: Sequence[Callable[..., Any]], observables: Sequence[str] = ("harmonic_intensities",)) -> ResponseBatch:
        for o in observables:
            if o not in OBSERVABLES:
                raise ValueError(f"unknown observable {o!r}; available: {OBSERVABLES}")
        need_amp = any(o in ("harmonic_amplitudes", "harmonic_intensities") for o in observables)
        if need_amp and not len(self.orders):
            raise ValueError("harmonic amplitudes need `orders`")
        rows: dict[str, list[Any]] = {o: [] for o in observables}
        axis = None
        for fn in fields:
            out = self._one(fn)
            if need_amp:
                om = np.asarray(self.orders, float) * self.omega
                amp = 1j * self.coupling * np.array([np.trapezoid(out["dipole"] * np.exp(-1j * w * out["t"]), out["t"]) for w in om])
                if "harmonic_amplitudes" in rows:
                    rows["harmonic_amplitudes"].append(amp)
                if "harmonic_intensities" in rows:
                    rows["harmonic_intensities"].append(np.abs(amp) ** 2)
            if "spectrum" in rows:
                h = np.asarray(out["harmonics"])
                if axis is None:
                    axis = h
                elif h.shape != axis.shape or not np.allclose(h, axis):
                    raise ValueError("fields gave different harmonic axes; fix n_cycles and pts_per_cycle")
                rows["spectrum"].append(np.asarray(out["spectrum"]))
            if "ionization" in rows:
                rows["ionization"].append(float(out.get("ionization_fraction", np.nan)))
        data = {k: np.asarray(v) for k, v in rows.items()}
        return ResponseBatch(data, {"harmonics": axis, "orders": list(self.orders), "model": self.name})


PE_OBSERVABLES = ("photoelectron_amplitudes", "photoelectron_spectrum", "photoelectron_yield")


@dataclass
class PhotoelectronResponse:
    """Photoelectron observables of one atom driven by given fields, on a grid of final energies and emission angles
    from the polarization axis.

    Models:
    * the strong-field approximation with rescattering (``semiclassical.sfa_photoelectrons``): ``Ip``, the Yukawa core
      (``screening``, ``Z``) or another ``core``, ``rescattering``, ``max_excursion`` and, the
      ground-state depletion of ``rate_model`` (None: undepleted). High energies need ``pts_per_cycle`` >= 200, and the
      spectrum is free of alias images only up to the energy where (sqrt(2 E) + A_max)^2 / 2 + Ip reaches 2 pi / dt.
    * a medium with ``response(E0, omega, n_cycles=, pts_per_cycle=, field_fn=)`` and
      ``photoelectron_spectrum(resp, p_grid)`` along the polarization axis (the 1D TDSE). Its angles must be 0 and pi;
      dP/dE = (dP/dp) / p at p = +-sqrt(2E).
    * a medium with ``photoelectrons(resp, energies, angles)`` (the 3D TDSE): the response runs with a surface at
      ``surface_radius`` and ``post_time`` of field-free propagation, and tSURFF in the run's gauge gives dP/dE dOmega
      at any angles.

    Observables:
    * ``photoelectron_amplitudes``: the complex SFA amplitude M(E, theta), flattened;
    * ``photoelectron_spectrum``: the density dP/dE dOmega (SFA), or dP/dE per direction (1D);
    * ``photoelectron_yield``: the integral over energies and directions (SFA: 2 pi int sin(theta) dtheta, trapezoid; 1D:
      the sum of both directions)."""
    omega: float
    energies: Sequence[float]
    angles: Sequence[float] = (0.0,)
    Ip: float = 0.5
    n_cycles: float = 8.0
    pts_per_cycle: int = 300
    rescattering: bool = True
    screening: float = 1.0
    Z: float = 1.0
    max_excursion: Optional[float] = None
    medium: Any = None
    surface_radius: float = 30.0
    post_time: float = 300.0
    name: str = ""
    rate_model: Optional[str] = None                      # the SFA's ground-state depletion
    core: Any = None                                      # the SFA's rescattering core (None: the Yukawa core of Z, screening)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = "photoelectrons:sfa" if self.medium is None else f"photoelectrons:{type(self.medium).__name__}"
        three_d = self.medium is not None and hasattr(self.medium, "photoelectrons")
        if self.medium is not None and not three_d and not set(np.round(np.asarray(self.angles, float), 9)) <= {0.0, round(float(np.pi), 9)}:
            raise ValueError("a 1D medium gives the spectrum along the polarization axis only: angles 0 and pi")

    @property
    def t_total(self) -> float:
        return self.n_cycles * 2 * np.pi / self.omega

    def _yield(self, dens: np.ndarray) -> float:
        en = np.asarray(self.energies, float)
        th = np.asarray(self.angles, float)
        if self.medium is not None and not hasattr(self.medium, "photoelectrons"):
            return float(sum(np.trapezoid(dens[:, k], en) for k in range(th.size)))     # 1D: the two directions
        # the SFA and the 3D TDSE give dP/dE dOmega: the solid-angle integral
        if th.size == 1:
            return float("nan")
        per_angle = np.array([np.trapezoid(dens[:, k], en) for k in range(th.size)])
        return float(2 * np.pi * np.trapezoid(per_angle * np.sin(th), th))

    def response(self, fields: Sequence[Callable[..., Any]], observables: Sequence[str] = ("photoelectron_spectrum",)) -> ResponseBatch:
        for o in observables:
            if o not in PE_OBSERVABLES:
                raise ValueError(f"unknown observable {o!r}; available: {PE_OBSERVABLES}")
        from ..semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes
        en = np.asarray(self.energies, float)
        th = np.asarray(self.angles, float)
        t = np.linspace(0.0, self.t_total, int(round(self.n_cycles * self.pts_per_cycle)) + 1)
        rows: dict[str, list[Any]] = {o: [] for o in observables}
        for fn in fields:
            if self.medium is None:
                r = sfa_photoelectron_amplitudes(np.asarray(fn(t), float), t, self.Ip, en, th, rescattering=self.rescattering,
                                                 screening=self.screening, Z=self.Z, max_excursion=self.max_excursion, omega=self.omega,
                                                 rate_model=self.rate_model, core=self.core)
                amp, dens = r["M"], r["density"]
            else:
                if "photoelectron_amplitudes" in rows:
                    raise ValueError("a TDSE medium gives densities, not SFA amplitudes")
                e_ref = getattr(fn, "peak_amplitude", None) or float(np.max(np.abs(fn(np.linspace(0.0, self.t_total, 4097)))))
                if hasattr(self.medium, "photoelectrons"):          # the 3D TDSE: tSURFF at the surface radius
                    resp = self.medium.response(float(e_ref) or 1e-12, self.omega, n_cycles=self.n_cycles, pts_per_cycle=self.pts_per_cycle,
                                                field_fn=fn, surface=self.surface_radius, post_time=self.post_time)
                    dens = self.medium.photoelectrons(resp, en, th)
                else:
                    resp = self.medium.response(float(e_ref) or 1e-12, self.omega, n_cycles=self.n_cycles, pts_per_cycle=self.pts_per_cycle,
                                                field_fn=fn, photoelectrons=True)
                    pg = np.sqrt(2.0 * en)
                    dens = np.zeros((en.size, th.size))
                    for k, ang in enumerate(th):
                        sgn = 1.0 if abs(ang) < 1e-9 else -1.0
                        dens[:, k] = np.asarray(self.medium.photoelectron_spectrum(resp, sgn * pg), float) / pg
                amp = None
            if "photoelectron_amplitudes" in rows:
                rows["photoelectron_amplitudes"].append(np.asarray(amp).ravel())
            if "photoelectron_spectrum" in rows:
                rows["photoelectron_spectrum"].append(np.asarray(dens).ravel())
            if "photoelectron_yield" in rows:
                rows["photoelectron_yield"].append(self._yield(np.asarray(dens)))
        data = {k: np.asarray(v) for k, v in rows.items()}
        return ResponseBatch(data, {"energies": en, "angles": th, "model": self.name})


@dataclass
class _SFAMedium:
    """The SFA single-atom response (``semiclassical.sfa.sfa_dipole_response``) with the medium interface; the same
    physics as ``media.GasJet``, without importing the media layer."""
    Ip: float
    depletion: bool = True
    rate_model: str = "adk"

    def response(self, E0: float, omega: float, **kwargs: Any) -> Any:
        from ..semiclassical.sfa import sfa_dipole_response
        kwargs.setdefault("depletion", self.depletion)
        kwargs.setdefault("rate_model", self.rate_model)
        return sfa_dipole_response(E0, omega, self.Ip, **kwargs)


def SFAResponse(Ip: float, omega: float, *, rate_model: str = "adk", depletion: bool = True, n_cycles: float = 8.0,
                pts_per_cycle: int = 400, orders: Sequence[int] = (), coupling: float = 1.0) -> MediumResponse:
    """The SFA with (optional) depletion as a response model (the response of ``media.GasJet``)."""
    return MediumResponse(_SFAMedium(Ip, depletion, rate_model), omega, n_cycles, pts_per_cycle, tuple(orders), coupling,
                          name=f"sfa:{rate_model}{'+depletion' if depletion else ''}",
                          capabilities=frozenset({"depletion"} if depletion else set()))


def amplitude_functional(model: Any, field_map: Any, observable: str = "harmonic_intensities", *,
                         select: Optional[Sequence[int]] = None,
                         reduce: Optional[Callable[[Any], Any]] = None) -> Callable[[np.ndarray], np.ndarray]:
    """F(alpha) for the expansion engine: for every amplitude vector in the batch, build ``field_map.field_fn(alpha)``,
    run the model, and return the observable row (optionally a column subset ``select``, or ``reduce(row)``)."""
    def F(alpha: np.ndarray) -> np.ndarray:
        alpha = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
        batch = model.response([field_map.field_fn(a) for a in alpha], (observable,))
        out = np.asarray(batch[observable])
        if out.ndim == 1:
            out = out[:, None]
        if select is not None:
            out = out[:, list(select)]
        if reduce is not None:
            out = np.asarray([reduce(r) for r in out])
        return out
    return F

def _ft_amplitudes(t: np.ndarray, d: np.ndarray, omega: float, orders: Any, coupling: float) -> np.ndarray:
    om = np.asarray(orders, float) * omega
    return 1j * coupling * np.array([np.trapezoid(d * np.exp(-1j * w * t), t) for w in om])


@dataclass
class QEDSemiclassicalResponse:
    """The electron of a ``qedhhg.SingleModeQED`` problem driven by the classical field of a single-mode amplitude:
    alpha -> E(t) = E_alpha f(t) cos(w t + phi) with E_alpha = 2 eps |alpha|, phi = -arg(alpha) and eps = sqrt(2 w) lambda / 2,
    so that a real alpha_0 gives the reference's E_0 = sqrt(2 w) lambda alpha_0.  The response model behind the
    expansion routes when they are compared with the exact grid solution of the same problem."""
    qed: Any                                               # a qedhhg.SingleModeQED problem (duck-typed)
    orders: Sequence[int]
    coupling: float = 1.0
    name: str = "qedhhg-semiclassical"
    capabilities: frozenset[str] = frozenset()

    @property
    def eps(self) -> float:
        return float(np.sqrt(2 * self.qed.omega) * self.qed.coupling / 2.0)

    def field_map(self) -> FieldMap:
        return FieldMap(float(self.qed.omega), float(self.qed.duration()), (self.qed.envelope,), (self.eps,), 0.0)

    def response(self, fields: Sequence[Any], observables: Sequence[str] = ("harmonic_amplitudes",)) -> ResponseBatch:
        rows: dict[str, list[Any]] = {o: [] for o in observables}
        for fn in fields:
            a = np.asarray(fn.amplitudes, complex).reshape(-1)
            if a.size != 1:
                raise ValueError("the single-mode QED model takes one driver amplitude")
            r = self.qed.semiclassical_dipole(2.0 * self.eps * abs(a[0]), -float(np.angle(a[0])))
            amp = _ft_amplitudes(np.asarray(r["t"]), np.asarray(r["dipole"]), self.qed.omega, self.orders, self.coupling)
            if "harmonic_amplitudes" in rows:
                rows["harmonic_amplitudes"].append(amp)
            if "harmonic_intensities" in rows:
                rows["harmonic_intensities"].append(np.abs(amp) ** 2)
        return ResponseBatch({k: np.asarray(v) for k, v in rows.items()}, {"orders": list(self.orders), "model": self.name})


def qed_phase_space(qed: Any) -> Any:
    """The driver of a ``qedhhg.SingleModeQED`` problem as a phase-space state: a displaced squeezed state with real
    alpha_0 and squeezing r = ``qed.squeezing`` widening the field quadrature (theta = pi in ``phasespace``)."""
    from ..phasespace import displaced_squeezed
    model = QEDSemiclassicalResponse(qed, (1,))
    return displaced_squeezed(float(qed.alpha0), float(qed.squeezing), np.pi, model.field_map(), label="SingleModeQED driver")


def qed_exact_amplitudes(qed: Any, orders: Sequence[int], coupling: float = 1.0) -> np.ndarray:
    """Harmonic amplitudes of the exact dipole <Psi|x|Psi>(t) of the grid solution (the first moment <d_q>, which is
    normally ordered): the exact reference of the expansion routes for this model."""
    out = qed.propagate()
    return _ft_amplitudes(np.asarray(out["t"]), np.asarray(out["dipole"]), qed.omega, orders, coupling)


def sfa_positive_p_functional(field_map: Any, Ip: float, omega: float, orders: Any, *, n_cycles: float = 8.0,
                              pts_per_cycle: int = 200, excursion_max: Optional[float] = None,
                              excursion_taper: Optional[float] = None, backend: str = "numpy",
                              depletion: Optional[str] = None) -> Callable[[Any, Any], np.ndarray]:
    """F(alpha, beta) for the positive-P route: the continued harmonic intensities D(q w) D(-q w) of the SFA
    (``semiclassical.sfa_complex``) at the integer ``orders``, for every pair (alpha_s, beta_s); for beta = alpha^* they
    equal the real SFA's spectrum at those orders (one kernel call). ``excursion_max`` (cycles) is the excursion window
    of ``sfa_dipole_response``; ``backend`` "numba" the compiled kernels; ``depletion="adk_cycle"`` the continued
    cycle-averaged depletion, on the real section ``SFAResponse(rate_model="adk_cycle")`` (None: no depletion)."""
    from ..semiclassical.sfa_complex import continued_spectrum, sfa_dipole_complex
    orders = np.asarray(orders, float)

    def F(alpha: Any, beta: Any) -> np.ndarray:
        alpha = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
        beta = np.asarray(beta, complex).reshape(alpha.shape)
        rows = []
        for a, b in zip(alpha, beta):
            partner = None if np.array_equal(b, np.conj(a)) else field_map.complex_field_fn(np.conj(b), np.conj(a))
            res = sfa_dipole_complex(field_map.complex_field_fn(a, b), partner, omega, Ip, n_cycles=n_cycles,
                                     pts_per_cycle=pts_per_cycle, backend=backend, excursion_max=excursion_max,
                                     excursion_taper=excursion_taper, depletion=depletion)
            h, S = continued_spectrum(res)
            idx = np.searchsorted(h, orders)
            rows.append(S[np.clip(idx, 0, h.size - 1)])
        return np.asarray(rows)
    F.capabilities = frozenset({"complex_field"})        # type: ignore[attr-defined]  # read by the positive-P route
    return F
