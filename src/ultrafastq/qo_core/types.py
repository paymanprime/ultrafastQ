# SPDX-License-Identifier: MIT
"""Data types shared routes (no physics here).

* :class:`FieldMap` — how mode amplitudes become a classical field.  Mode k has a real envelope u_k(t) (peak 1 for the
  fundamental mode), a carrier frequency, a carrier-envelope phase and a field per unit amplitude eps_k, and

      E_alpha(t) = sum_k 2 eps_k u_k(t) [x_k cos(w t + phi) + y_k sin(w t + phi)],   alpha_k = x_k + i y_k,

  i.e. E = 2 Re sum_k alpha_k eps_k u_k(t) exp(-i(w t + phi)).  Amplitudes are in photon units (|alpha|^2 counts photons
  in the normal order), so eps_k = E_0 / (2 sqrt(nbar_k)) for a mode whose normally ordered mean peak field squared is
  E_0^2.  The positive-P pair (alpha, beta) gives the complex field
  E_ab(t) = sum_k eps_k u_k(t) [alpha_k exp(-i(w t + phi)) + beta_k exp(+i(w t + phi))], equal to E_alpha when beta = alpha*.
* :class:`ResponseBatch` — arrays keyed by observable, one row per field sample.
* :class:`ValidityReport` — named diagnostics with thresholds and a verdict.
* :class:`RouteResult` — the output of a route: value(s) in a stated operator ordering, an uncertainty budget,
  corrections by order, a validity report and provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, KeysView, Mapping, Sequence

import numpy as np

__all__ = ["FieldMap", "ResponseBatch", "ValidityReport", "RouteResult", "ORDERINGS"]

ORDERINGS = ("normal", "symmetric", "antinormal")


@dataclass(frozen=True)
class FieldMap:
    """Mode amplitudes -> classical field on the medium's time window [0, t_total]."""
    omega: float
    t_total: float
    envelopes: tuple[Callable[[Any], Any], ...]     # callables u_k(t), real
    eps: tuple[float, ...]                          # field per unit amplitude, per mode (atomic units)
    cep: float = 0.0

    @property
    def n_modes(self) -> int:
        return len(self.envelopes)

    def field_fn(self, alpha: Sequence[complex]) -> Callable[[Any], Any]:
        """The real field E_alpha(t) for one amplitude vector."""
        a = np.asarray(alpha, complex).reshape(-1)
        if a.size != self.n_modes:
            raise ValueError(f"expected {self.n_modes} amplitudes, got {a.size}")
        w, phi, eps, env = self.omega, self.cep, self.eps, self.envelopes

        def fn(t: Any) -> Any:
            t = np.asarray(t, float)
            ph = w * t + phi
            out = np.zeros_like(t)
            for k in range(a.size):
                out = out + 2.0 * eps[k] * env[k](t) * (a[k].real * np.cos(ph) + a[k].imag * np.sin(ph))
            return out
        fn.amplitudes = a                                   # type: ignore[attr-defined]  # a field carries its amplitudes
        # the shot's peak field amplitude: exact for one mode (2 eps |alpha| times the envelope peak, 1 for sin^2);
        # the grid maximum otherwise
        if a.size == 1:
            fn.peak_amplitude = float(2.0 * eps[0] * abs(a[0]))   # type: ignore[attr-defined]
        else:
            tt = np.linspace(0.0, self.t_total, 4097)
            fn.peak_amplitude = float(np.max(np.abs(fn(tt))))     # type: ignore[attr-defined]
        return fn

    def complex_field_fn(self, alpha: Sequence[complex], beta: Sequence[complex]) -> Callable[[Any], Any]:
        """The complex field of a positive-P pair; real (and equal to ``field_fn(alpha)``) when beta = alpha*."""
        a = np.asarray(alpha, complex).reshape(-1)
        b = np.asarray(beta, complex).reshape(-1)
        w, phi, eps, env = self.omega, self.cep, self.eps, self.envelopes

        def fn(t: Any) -> Any:
            t = np.asarray(t, float)
            em = np.exp(-1j * (w * t + phi))
            out = np.zeros(t.shape, complex)
            for k in range(a.size):
                out = out + eps[k] * env[k](t) * (a[k] * em + b[k] / em)
            return out
        fn.amplitudes = (a, b)                              # type: ignore[attr-defined]
        return fn

    def peak_field(self, alpha: Sequence[complex]) -> float:
        """Peak of |2 eps_k alpha_k| for a single-mode map (the classical peak amplitude of the shot)."""
        a = np.asarray(alpha, complex).reshape(-1)
        return float(2.0 * self.eps[0] * abs(a[0])) if self.n_modes == 1 else float("nan")


@dataclass
class ResponseBatch:
    """Observable arrays, one row per field sample (``data[name][i]``)."""
    data: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __contains__(self, key: object) -> bool:
        return key in self.data

    def keys(self) -> KeysView[str]:
        return self.data.keys()


#: the verdicts that pass: the route is valid where it ran, or exact
PASSING_VERDICTS = ("valid", "exact")


@dataclass(frozen=True)
class ValidityReport:
    """Diagnostics: ``{name: (value, threshold, passed)}`` and a verdict (``"valid"``, ``"marginal"``, ``"invalid"``,
    ``"unassessed"``, ``"not applicable"``, or a route-specific label such as ``"exact"``)."""
    diagnostics: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    verdict: str = "valid"
    note: str = ""

    @property
    def passed(self) -> bool:
        """The verdict passes (:data:`PASSING_VERDICTS`) and so does every diagnostic."""
        return self.verdict in PASSING_VERDICTS and all(bool(v[2]) for v in self.diagnostics.values())

    def to_dict(self) -> dict[str, Any]:
        return {"diagnostics": {k: list(v) for k, v in self.diagnostics.items()}, "verdict": self.verdict, "note": self.note}


@dataclass
class RouteResult:
    """Output of a route.  ``value`` is the main result (a scalar ``UncertainValue`` or an array), in ``ordering``;
    ``corrections`` holds the series terms by order (for expansion routes); ``budget`` the uncertainty contributions;
    ``validity`` the report; ``extra`` route-specific outputs (for the routes that wrap a function of the library: its native dict)."""
    route: str
    ordering: str
    value: Any
    budget: Any = None
    corrections: Mapping[str, Any] = field(default_factory=dict)
    validity: ValidityReport = field(default_factory=lambda: ValidityReport({}, "unassessed"))
    provenance: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ordering not in ORDERINGS + ("native",):
            raise ValueError(f"ordering must be one of {ORDERINGS + ('native',)}")
