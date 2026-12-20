# SPDX-License-Identifier: MIT
"""The field object.

A field on the uniform time grid t_j (a.u.) is a carrier plus fluctuations,

    E(t) = E_c(t) + sum_j g_j(t) (xi_j - <xi_j>),

over the real amplitude coordinates xi = (x_1..x_K, y_1..y_K) of K modes (alpha_k = x_k + i y_k, the convention of
``phasespace.GaussianState``), with the patterns g_j(t) on the grid and the K-mode state of the amplitudes: its Gaussian
part (``state``: mean mu, normally ordered N_kl = <da_k^dag da_l>, M_kl = <da_k da_l>) and an optional non-Gaussian
part (:class:`NonGaussianPart`: weighted samples of the amplitudes in a stated representation, or the Fock-space
density matrix of a few principal modes; ``state`` then holds the moment-matched Gaussian).  In the *mode form*, the
form the drivers fill, the patterns are those of temporal envelopes u_k on a carrier,

    E(t) = sum_k eps_k u_k(t) [a_k e^{-i theta} + a_k^dag e^{i theta}],   theta = omega t + cep,
    g_{x_k} = 2 eps_k u_k cos(theta),   g_{y_k} = 2 eps_k u_k sin(theta),   E_c = sum_j g_j <xi_j>,

the field map ``qo_core.FieldMap`` of the drivers sampled on the grid.  A propagation acts on the carrier and, through
its tangent map, on the patterns (the *pattern form*: the state of the amplitudes is unchanged, the patterns carry the
propagation), so the Gaussian fluctuations of any driver can be followed through a linear or linearized propagator.

The two-time covariance of the fluctuations in representation R (P: normally ordered, W: symmetric, Q: anti-normally
ordered) is C_R(t, t') = g(t)^T V_R g(t'), V_R = ``state.cov_real(R)``.

Round trips (the kernel's checks; ``benchmarks.records_engines_molecules_uq``): a driver's phase-space state through
:func:`from_driver` and :meth:`FieldObject.phase_space` to round-off; :meth:`FieldObject.to_multimode_gaussian` and
:func:`from_mode_state` (the quadrature convention of ``gaussian_multimode``); :meth:`FieldObject.spectrum` and
:meth:`FieldObject.field_from_spectrum`; :meth:`FieldObject.to_si` and :meth:`FieldObject.from_si`;
:meth:`FieldObject.mode_spec` and :meth:`FieldObject.from_mode_spec` (Hermite-Gauss envelopes of ``modes.temporal``).
:meth:`FieldObject.propagate` follows the field through any map of the grid's fields (exactly for a linear map, along
the tangent map otherwise); :meth:`FieldObject.propagate_uppe` uses ``propagation.uppe`` (plane waves) as the map.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..units import AU_FIELD_V_PER_M, AU_TIME_S

__all__ = ["FieldObject", "NonGaussianPart", "from_driver", "from_mode_state", "two_time_covariance", "REPRESENTATIONS"]

REPRESENTATIONS = ("P", "W", "Q")


def two_time_covariance(patterns: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """C(t_i, t_j) = sum_ab g_a(t_i) V_ab g_b(t_j) for patterns g (2K, n_t) and the covariance V (2K, 2K) of the real
    amplitude coordinates (module docstring)."""
    G = np.asarray(patterns, float)
    V = np.asarray(cov, float)
    if V.shape != (G.shape[0], G.shape[0]):
        raise ValueError("the covariance must be 2K x 2K for 2K patterns")
    return G.T @ V @ G


@dataclass(frozen=True)
class NonGaussianPart:
    """The non-Gaussian part of a field's mode state.

    ``kind="samples"``: ``amplitudes`` (S, K) complex samples of the K mode amplitudes with ``weights`` (S,) in the
    representation ``representation`` (P, W or Q: the sampled density of that quasi-probability).
    ``kind="fock"``: the density matrix ``rho`` of the principal modes ``modes`` (indices into the K modes) in the
    product Fock basis truncated at ``n_max`` photons per mode (index n_1 (n_max+1)^(m-1) + ... + n_m)."""
    kind: str
    amplitudes: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    representation: str = "W"
    modes: tuple = ()
    rho: Optional[np.ndarray] = None
    n_max: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind == "samples":
            a = np.atleast_2d(np.asarray(self.amplitudes, complex))
            w = np.full(a.shape[0], 1.0 / a.shape[0]) if self.weights is None else np.asarray(self.weights, float).reshape(-1)
            if w.size != a.shape[0] or not np.isfinite(w).all() or w.sum() <= 0:
                raise ValueError("one finite weight per sample, with a positive sum")
            if self.representation not in REPRESENTATIONS:
                raise ValueError(f"representation must be one of {REPRESENTATIONS}")
            object.__setattr__(self, "amplitudes", a)
            object.__setattr__(self, "weights", w / w.sum())
        elif self.kind == "fock":
            rho = np.asarray(self.rho, complex)
            m = len(self.modes)
            d = (int(self.n_max) + 1) ** m
            if m == 0 or rho.shape != (d, d):
                raise ValueError(f"rho must be {d} x {d} for {m} modes at n_max = {self.n_max}")
            if not np.allclose(rho, rho.conj().T, atol=1e-10):
                raise ValueError("rho must be Hermitian")
            object.__setattr__(self, "rho", rho)
            object.__setattr__(self, "modes", tuple(int(k) for k in self.modes))
        else:
            raise ValueError('kind is "samples" or "fock"')

    def ladder(self, which: int) -> np.ndarray:
        """The annihilation operator of the ``which``-th principal mode on the truncated product basis (kind "fock")."""
        if self.kind != "fock":
            raise ValueError("ladder operators belong to the Fock part")
        n1 = int(self.n_max) + 1
        a1 = np.diag(np.sqrt(np.arange(1, n1)), 1)
        ops = [np.eye(n1)] * len(self.modes)
        ops = list(ops)
        ops[int(which)] = a1
        out = ops[0]
        for o in ops[1:]:
            out = np.kron(out, o)
        return out

    def moments(self) -> dict[str, np.ndarray]:
        """The first and normally ordered second moments over the modes it holds: ``mu`` (m,), ``N`` and ``M`` (m, m).
        Samples in P give them directly; in W and Q the vacuum share 1/2 or 1 is removed from <|alpha|^2>."""
        if self.kind == "samples":
            a, w = self.amplitudes, self.weights
            mu = w @ a
            da = a - mu
            N = (da.conj().T * w) @ da
            M = (da.T * w) @ da
            shift = {"P": 0.0, "W": 0.5, "Q": 1.0}[self.representation]
            N = N - shift * np.eye(a.shape[1])
            return {"mu": mu, "N": 0.5 * (N + N.conj().T), "M": 0.5 * (M + M.T)}
        ops = [self.ladder(i) for i in range(len(self.modes))]
        mu = np.array([np.trace(self.rho @ A) for A in ops])
        m = len(ops)
        N = np.zeros((m, m), complex)
        M = np.zeros((m, m), complex)
        for i in range(m):
            for j in range(m):
                N[i, j] = np.trace(self.rho @ (ops[i].conj().T @ ops[j])) - np.conj(mu[i]) * mu[j]
                M[i, j] = np.trace(self.rho @ (ops[i] @ ops[j])) - mu[i] * mu[j]
        return {"mu": mu, "N": 0.5 * (N + N.conj().T), "M": 0.5 * (M + M.T)}


def _mode_patterns(theta: np.ndarray, envelopes: np.ndarray, eps: np.ndarray) -> np.ndarray:
    env = np.asarray(envelopes, float) * np.asarray(eps, float)[:, None]
    return np.concatenate([2.0 * env * np.cos(theta), 2.0 * env * np.sin(theta)], axis=0)


@dataclass(frozen=True)
class FieldObject:
    """A field on a uniform time grid: carrier, Gaussian fluctuations of K modes and an optional non-Gaussian part
    (module docstring).  Construct it with :func:`from_driver`, :func:`from_mode_state` or :meth:`classical`."""
    t: np.ndarray
    carrier: np.ndarray
    patterns: np.ndarray
    state: Any
    omega: Optional[float] = None
    cep: float = 0.0
    envelopes: Optional[np.ndarray] = None
    eps: Optional[np.ndarray] = None
    nongaussian: Optional[NonGaussianPart] = None
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = np.asarray(self.t, float).reshape(-1)
        if t.size < 2:
            raise ValueError("the time grid needs at least two points")
        dt = np.diff(t)
        if not np.allclose(dt, dt[0], rtol=1e-9, atol=1e-12 * max(1.0, abs(t).max())):
            raise ValueError("the time grid must be uniform")
        object.__setattr__(self, "t", t)
        c = np.asarray(self.carrier, float).reshape(-1)
        if c.size != t.size:
            raise ValueError("the carrier must be sampled on the time grid")
        object.__setattr__(self, "carrier", c)
        G = np.atleast_2d(np.asarray(self.patterns, float))
        K = self.state.n_modes
        if G.shape != (2 * K, t.size):
            raise ValueError(f"patterns must be (2K, n_t) = ({2 * K}, {t.size})")
        object.__setattr__(self, "patterns", G)
        if self.envelopes is not None:
            object.__setattr__(self, "envelopes", np.atleast_2d(np.asarray(self.envelopes, float)))
            object.__setattr__(self, "eps", np.asarray(self.eps, float).reshape(-1))

    # ------------------------------------------------------------------ grid
    @property
    def n_t(self) -> int:
        return int(self.t.size)

    @property
    def n_modes(self) -> int:
        return int(self.state.n_modes)

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    @property
    def mode_form(self) -> bool:
        """Whether the patterns are those of temporal envelopes on a carrier (module docstring)."""
        return self.envelopes is not None and self.omega is not None

    @property
    def frequencies(self) -> np.ndarray:
        """The angular frequencies of :meth:`spectrum` (a.u., numpy's FFT order)."""
        return 2 * np.pi * np.fft.fftfreq(self.n_t, self.dt)

    # ------------------------------------------------------------------ fields and moments
    def theta(self) -> np.ndarray:
        if self.omega is None:
            raise ValueError("a field in the pattern form has no carrier phase")
        return float(self.omega) * self.t + float(self.cep)

    def field(self, alpha: Any) -> np.ndarray:
        """The field of amplitude vector(s) ``alpha`` ((K,) or (S, K)) on the grid: the carrier plus the patterns at
        alpha - mu (shape (n_t,) or (S, n_t))."""
        a = np.asarray(alpha, complex)
        single = a.ndim == 1
        a = np.atleast_2d(a)
        if a.shape[1] != self.n_modes:
            raise ValueError(f"expected {self.n_modes} amplitudes per sample")
        xi = np.concatenate([(a - self.state.mu).real, (a - self.state.mu).imag], axis=1)
        out = self.carrier[None, :] + xi @ self.patterns
        return out[0] if single else out

    def covariance(self, representation: str = "W") -> np.ndarray:
        """The two-time covariance C_R(t, t') of the fluctuations (n_t, n_t) in representation P, W or Q (module
        docstring); with a non-Gaussian part of samples, the samples' own covariance in their representation."""
        if representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}")
        return two_time_covariance(self.patterns, self.state.cov_real(representation))

    def variance(self, representation: str = "W") -> np.ndarray:
        """The diagonal of :meth:`covariance` without forming the matrix."""
        V = self.state.cov_real(representation)
        return np.einsum("an,ab,bn->n", self.patterns, V, self.patterns)

    def sample(self, n: int, representation: str = "W", rng: Any = None) -> np.ndarray:
        """``n`` field realizations (n, n_t) of the representation's density: from the non-Gaussian samples (resampled
        with their weights) when they are in that representation, else from the Gaussian part."""
        rng = np.random.default_rng(rng)
        ng = self.nongaussian
        if ng is not None and ng.kind == "samples" and ng.representation == representation:
            idx = rng.choice(ng.amplitudes.shape[0], size=int(n), p=ng.weights)
            return self.field(ng.amplitudes[idx])
        return self.field(self.state.sample(representation, int(n), rng=rng))

    # ------------------------------------------------------------------ spectra and units
    def spectrum(self, signal: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """(omega, E(omega)) with E(omega) = int E(t) e^{i omega t} dt on the grid (the carrier, or ``signal``):
        dt times the inverse-sign FFT, referred to t[0]; omega in numpy's FFT order (:attr:`frequencies`)."""
        s = self.carrier if signal is None else np.asarray(signal, float)
        w = self.frequencies
        return w, self.dt * np.fft.ifft(s) * self.n_t * np.exp(1j * w * self.t[0])

    def field_from_spectrum(self, spectrum: np.ndarray) -> np.ndarray:
        """The inverse of :meth:`spectrum`: the real field on the grid from E(omega) on :attr:`frequencies`."""
        w = self.frequencies
        e = np.fft.fft(np.asarray(spectrum, complex) * np.exp(-1j * w * self.t[0])) / (self.n_t * self.dt)
        return e.real

    def to_si(self) -> dict[str, Any]:
        """The field in SI units: t (s), carrier and patterns (V/m), omega (rad/s), eps (V/m per unit amplitude),
        with the state of the amplitudes (dimensionless) unchanged."""
        out = {"t": self.t * AU_TIME_S, "carrier": self.carrier * AU_FIELD_V_PER_M,
               "patterns": self.patterns * AU_FIELD_V_PER_M, "state": self.state, "cep": float(self.cep),
               "omega": None if self.omega is None else float(self.omega) / AU_TIME_S,
               "envelopes": self.envelopes, "eps": None if self.eps is None else self.eps * AU_FIELD_V_PER_M,
               "nongaussian": self.nongaussian, "label": self.label, "meta": dict(self.meta)}
        return out

    @classmethod
    def from_si(cls, d: dict[str, Any]) -> "FieldObject":
        """The inverse of :meth:`to_si`."""
        return cls(np.asarray(d["t"], float) / AU_TIME_S, np.asarray(d["carrier"], float) / AU_FIELD_V_PER_M,
                   np.asarray(d["patterns"], float) / AU_FIELD_V_PER_M, d["state"],
                   None if d["omega"] is None else float(d["omega"]) * AU_TIME_S, float(d["cep"]), d["envelopes"],
                   None if d["eps"] is None else np.asarray(d["eps"], float) / AU_FIELD_V_PER_M, d["nongaussian"],
                   d["label"], dict(d["meta"]))

    # ------------------------------------------------------------------ the library's state types
    def field_map(self) -> Any:
        """The ``qo_core.FieldMap`` of the mode form, its envelopes interpolated linearly between the grid points (equal
        on the grid)."""
        from ..qo_core import FieldMap
        if not self.mode_form:
            raise ValueError("only a field in the mode form has a field map")
        t0, t1 = float(self.t[0]), float(self.t[-1])
        envs = tuple((lambda tt, u=u: np.interp(np.asarray(tt, float), self.t, u, left=0.0, right=0.0)) for u in self.envelopes)
        if abs(t0) > 1e-12 * max(1.0, abs(t1)):
            raise ValueError("the field map's window starts at t = 0: shift the grid")
        return FieldMap(float(self.omega), t1, envs, tuple(float(e) for e in self.eps), float(self.cep))

    def phase_space(self) -> Any:
        """The ``phasespace.GaussianState`` of the mode form with its :meth:`field_map` (the drivers' type)."""
        st = self.state
        return replace(st, field_map=self.field_map(), label=self.label or st.label)

    def to_multimode_gaussian(self) -> Any:
        """The Gaussian part as a ``gaussian_multimode.MultimodeGaussianState`` (interleaved quadratures x = sqrt2 Re a,
        p = sqrt2 Im a, symmetric covariance with vacuum 1/2): the inverse of ``phasespace.from_quadratures``."""
        from ..gaussian_multimode.core import MultimodeGaussianState
        st = self.state
        K = st.n_modes
        N, M = st.N, st.Mm
        xx = N.real + M.real + 0.5 * np.eye(K)
        pp = N.real - M.real + 0.5 * np.eye(K)
        xp = M.imag + N.imag
        px = M.imag - N.imag
        V = np.zeros((2 * K, 2 * K))
        V[0::2, 0::2], V[1::2, 1::2], V[0::2, 1::2], V[1::2, 0::2] = xx, pp, xp, px
        mean = np.zeros(2 * K)
        mean[0::2], mean[1::2] = np.sqrt(2.0) * st.mu.real, np.sqrt(2.0) * st.mu.imag
        return MultimodeGaussianState(mean, 0.5 * (V + V.T))

    def mode_spec(self) -> list:
        """The temporal modes as ``modes.Mode`` objects (carrier "time") carrying their sampled envelopes
        (``meta["function"]``) and fields per unit amplitude (``meta["eps"]``): Hermite-Gauss envelopes keep their centre
        and width (``meta["hermite_gauss"]`` of the field), others are labelled by the centroid and rms width of u_k^2."""
        from ..modes.spec import Mode
        if not self.mode_form:
            raise ValueError("only a field in the mode form has temporal modes")
        hg = self.meta.get("hermite_gauss")
        out = []
        for k, u in enumerate(self.envelopes):
            w = u**2
            c = float(np.sum(w * self.t) / np.sum(w))
            s = float(np.sqrt(np.sum(w * (self.t - c) ** 2) / np.sum(w)))
            m = {"function": u.copy(), "eps": float(self.eps[k])}
            if hg is not None:
                out.append(Mode("time", k, float(hg["center"]), float(hg["width"]), "hermite_gauss", m))
            else:
                out.append(Mode("time", k, c, s, None, m))
        return out

    @classmethod
    def from_mode_spec(cls, spec: Sequence[Any], t: Any, state: Any, omega: float, *, eps: Optional[Sequence[float]] = None,
                       cep: float = 0.0, label: str = "") -> "FieldObject":
        """A field in the mode form on the temporal modes of ``spec``: their sampled envelopes (``meta["function"]`` on
        the grid ``t``, as :meth:`mode_spec` gives them) or, for a Hermite-Gauss spec of one centre and width without
        them, ``modes.temporal.hermite_gauss_modes`` scaled to a unit peak of the lowest; ``eps`` defaults to the modes'
        ``meta["eps"]``."""
        from ..modes.temporal import hermite_gauss_modes
        t = np.asarray(t, float)
        meta: dict = {}
        if all("function" in m.meta for m in spec):
            U = np.array([np.asarray(m.meta["function"], float) for m in spec])
        else:
            c, w = float(spec[0].center), float(spec[0].width)
            if any(m.basis != "hermite_gauss" or m.center != c or m.width != w for m in spec):
                raise ValueError("modes without sampled envelopes must be Hermite-Gauss of one centre and width")
            U = np.array([np.asarray(m.meta["function"], float) for m in hermite_gauss_modes(t, c, w, len(spec))])
            U = U / np.max(np.abs(U[0]))
        if all(m.basis == "hermite_gauss" for m in spec):
            meta["hermite_gauss"] = {"center": float(spec[0].center), "width": float(spec[0].width)}
        e = [float(m.meta["eps"]) for m in spec] if eps is None else list(eps)
        return from_mode_state(t, state, U, e, omega, cep=cep, label=label, meta=meta)

    # ------------------------------------------------------------------ propagation
    def propagate(self, fmap: Callable[[np.ndarray], np.ndarray], *, linear: bool = False, step: float = 1e-4,
                  label: str = "") -> "FieldObject":
        """The field after the map ``fmap`` (a real field on the grid -> a real field on the same grid): the carrier
        through ``fmap`` and every pattern through its tangent map, exactly when ``linear`` (fmap(g)), else by central
        differences of relative size ``step`` around the carrier.  The result is in the pattern form (the state of the
        amplitudes unchanged)."""
        c_out = np.asarray(fmap(self.carrier), float)
        G = np.empty_like(self.patterns)
        if linear:
            for j, g in enumerate(self.patterns):
                G[j] = np.asarray(fmap(g), float)
        else:
            scale = max(float(np.max(np.abs(self.carrier))), 1e-300)
            for j, g in enumerate(self.patterns):
                gn = float(np.max(np.abs(g)))
                if gn == 0:
                    G[j] = 0.0
                    continue
                h = step * scale / gn
                G[j] = (np.asarray(fmap(self.carrier + h * g), float) - np.asarray(fmap(self.carrier - h * g), float)) / (2 * h)
        return FieldObject(self.t, c_out, G, self.state, None, 0.0, None, None, self.nongaussian, label or self.label,
                           {**self.meta, "propagated": True})

    def propagate_uppe(self, z: float, gas: Any, *, linear: Optional[bool] = None, step: float = 1e-4, **kw: Any) -> "FieldObject":
        """:meth:`propagate` with ``propagation.uppe.propagate_uppe`` for plane waves (``q=None``) over the length ``z``
        (m) in ``gas`` (keywords go to it; the field must vanish at the window's edges).  The map is linear without the
        Kerr and ionization terms (``kerr=False, ionization=False``), which ``linear=None`` detects."""
        from ..propagation.uppe import propagate_uppe
        t_si = self.t * AU_TIME_S
        if linear is None:
            linear = not kw.get("kerr", True) and not kw.get("ionization", True)

        def fmap(e_au: np.ndarray) -> np.ndarray:
            r = propagate_uppe(np.asarray(e_au, float) * AU_FIELD_V_PER_M, t_si, None, [0.0, float(z)], gas, **kw)
            return np.asarray(r["E"], float).reshape(-1) / AU_FIELD_V_PER_M
        return self.propagate(fmap, linear=bool(linear), step=step, label=self.label + " (UPPE)")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def classical(cls, t: Any, E: Any, label: str = "classical") -> "FieldObject":
        """A classical field without fluctuations (one vacuum mode with zero patterns)."""
        from ..phasespace import GaussianState
        t = np.asarray(t, float)
        st = GaussianState(np.zeros(1), np.zeros((1, 1)), np.zeros((1, 1)))
        return cls(t, np.asarray(E, float), np.zeros((2, t.size)), st, label=label)


def from_mode_state(t: Any, state: Any, envelopes: Any, eps: Sequence[float], omega: float, *, cep: float = 0.0,
                    nongaussian: Optional[NonGaussianPart] = None, label: str = "", meta: Optional[dict] = None) -> FieldObject:
    """A field in the mode form: the K-mode state ``state`` (a ``phasespace.GaussianState``, or a
    ``gaussian_multimode.MultimodeGaussianState`` in the quadrature convention) on the envelopes (K, n_t) sampled on the
    grid ``t`` with the fields per unit amplitude ``eps`` and the carrier ``omega``, ``cep``."""
    from ..phasespace import GaussianState, from_quadratures
    if not isinstance(state, GaussianState):
        state = from_quadratures(state.mean, state.cov)
    t = np.asarray(t, float)
    U = np.atleast_2d(np.asarray(envelopes, float))
    e = np.asarray(eps, float).reshape(-1)
    if U.shape != (state.n_modes, t.size) or e.size != state.n_modes:
        raise ValueError("one envelope sampled on the grid and one eps per mode")
    th = float(omega) * t + float(cep)
    G = _mode_patterns(th, U, e)
    carrier = state.mean_real() @ G
    return FieldObject(t, carrier, G, state, float(omega), float(cep), U, e, nongaussian, label, dict(meta or {}))


def from_driver(driver: Any, mean_E0: float, omega: float, *, n_t: int = 2048, n_cycles: float = 8.0, nbar: float = 1e12,
                cep: float = 0.0, mode_weights: Optional[Sequence[float]] = None) -> FieldObject:
    """The field object of a driver (``drivers.sources``): its phase-space state (``Driver.phase_space``, the same
    arguments) with the envelopes of its field map sampled on n_t points of [0, t_total].

    A two-colour driver (``PumpProbeDriver``) is its ``base`` driver's field with the classical second colour added to
    the carrier: ``ratio * mean_E0 * f2(t - delay) cos(q omega t + phi)`` (its sin² envelope ``f2``, as in
    ``PumpProbeDriver.field_fn``), which carries no fluctuations of its own."""
    if type(driver).__name__ == "PumpProbeDriver":
        fo = from_driver(driver.base, mean_E0, omega, n_t=n_t, n_cycles=n_cycles, nbar=nbar, cep=cep,
                         mode_weights=mode_weights)
        t_total = float(n_cycles) * 2 * np.pi / float(omega)
        t2 = fo.t - float(driver.delay_cycles) * 2 * np.pi / float(omega)
        env2 = np.where((t2 >= 0) & (t2 <= t_total), np.sin(np.pi * np.clip(t2 / t_total, 0, 1)) ** 2, 0.0)
        probe = float(driver.ratio) * float(mean_E0) * env2 * np.cos(float(driver.harmonic_of_pump) * float(omega) * fo.t
                                                                     + float(driver.rel_phase))
        meta = {**fo.meta, "second_colour": {"ratio": float(driver.ratio), "frequency_ratio": float(driver.harmonic_of_pump),
                                             "delay_cycles": float(driver.delay_cycles), "rel_phase": float(driver.rel_phase)}}
        return replace(fo, carrier=fo.carrier + probe, label=f"{driver.name}: {fo.label} with a classical second colour",
                       meta=meta)
    st = driver.phase_space(mean_E0, omega, n_cycles=n_cycles, nbar=nbar, cep=cep, mode_weights=mode_weights)
    fm = st.field_map
    t = np.linspace(0.0, fm.t_total, int(n_t))
    U = np.array([np.asarray(u(t), float) * np.ones_like(t) for u in fm.envelopes])
    plain = replace(st, field_map=None)
    # its units, as a figure reads them: a driver's field is in atomic units on an a.u. time grid
    meta = {**dict(getattr(st, "meta", {}) or {}), "units": "a.u.", "t_label": "t (a.u.)"}
    return from_mode_state(t, plain, U, fm.eps, fm.omega, cep=fm.cep, label=st.label, meta=meta)
