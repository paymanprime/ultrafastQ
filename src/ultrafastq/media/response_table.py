# SPDX-License-Identifier: MIT
"""Single-atom (or single-cell) harmonic amplitudes on an intensity-CEP-wavelength grid.

Macroscopic harmonic generation needs the complex harmonic amplitude of one emitter at every local intensity of the
focus, and for few-cycle drivers and wavelength scans at every carrier-envelope phase and wavelength.  The propagation
models read it from ad-hoc grids: :func:`propagation.harmonic_rz.macroscopic_hhg` takes |D|^2 on the FFT axis of
:func:`propagation.macroscopic_bsv.single_atom_grid` (integrated over each band, with a model dipole phase), and
:func:`propagation.rzt.macroscopic_hhg_rzt` runs the SFA at every point of the jet.  A :class:`ResponseTable` holds the
amplitude and the phase once, on a grid, with an estimate of its own interpolation error.

**The amplitude.**  For a response with dipole acceleration a(t) on the uniform samples t_n of a pulse whose envelope
peaks at t_c, the table stores (atomic units)

    D_q(I, phi, lambda) = dt sum_n a(t_n) w(t_n) exp[i q omega (t_n - t_c)],

the windowed Fourier coefficient at the exact harmonic frequency q omega.  For a cell the derivative of its current
takes the place of a(t).  w(t) = sin^2[pi (t - t_0)/(t_last - t_0)] is the Hann window over the record, the window of
:func:`semiclassical.sfa.sfa_dipole_response` and of :func:`numerics.spectra.spectrum_from_acceleration`.  D_q is the
coefficient of exp(-i q omega t) in the emitted field, the convention of the harmonic envelopes of
:mod:`propagation.harmonic_rz` and :mod:`propagation.rzt` (relative to exp[i (k_q z - q omega t)]; the complex conjugate
of numpy's rfft, which rzt takes).  Its time origin is the envelope peak, so its phase is the harmonic phase relative to
the carrier there and does not depend on where the record starts.  At a sampling frequency Omega_k of the SFA,
D(Omega_k) = conj(A_k) exp(-i Omega_k t_c) with A_k the SFA's ``amplitude`` (an identity to round-off).

**Why the exact frequency.**  D_q is an analytic function of the drive, so it can be interpolated at the rate of the
interpolant.  The peak within +-0.5 orders is the largest of a few discrete samples: it jumps from one sample to the
next as the line shifts with intensity (the blue shift of the dipole phase over the envelope, and depletion), and its
phase is read at a frequency that moves, which adds the slope of the line's spectral phase (the emission time) to the
harmonic phase.  The exact coefficient is the source of the propagation equation at the harmonic's frequency, and it
is defined at every order wherever the FFT samples fall: those of the SFA, whose grid includes both ends of the pulse,
lie between the integer orders.  ``read="peak"`` (the sample of largest modulus within +-0.5 orders) and
``read="band"`` (the square root of the band integral over [q - 1/2, q + 1/2) that harmonic_rz uses, with the phase of
the exact coefficient) remain available for peak-based and band-based observables.

**Carrier-envelope phase.**  The adapters drive E(t) = E_0 f(t - t_c) cos[omega (t - t_c) + phi]: phi is the carrier
phase at the envelope peak.  A shift of the carrier by phi/omega under a fixed envelope multiplies the coefficient by
exp(-i q phi), up to the change of the envelope at the emission times, so the table interpolates the de-rotated
G_q = exp(i m_q phi) D_q (m_q = round(q)), which is 2 pi-periodic and varies slowly with phi, and restores the factor
afterwards.  With inversion symmetry (the SFA with the 1s or Gaussian dipole, the soft-core atom) E -> -E reverses the
dipole, so D_q(phi + pi) = -D_q(phi) at every intensity; on a uniform CEP grid with an even number of nodes the
interpolant inherits the identity to the precision of the data.  The log-amplitude spline carries the round-off of the
weakest nodes of a line (absolute in D, so relative to their own small amplitude) into the stronger ones: for argon's
4-cycle SFA the identity holds between the nodes to 1.6e-9 of the largest amplitude in log-phase mode, against 3e-13
at the nodes and in complex mode.

**Interpolation.** One axis after the other (intensity, phase, wavelength): cubic not-a-knot splines in ln I (or
linear), a periodic cubic spline in phi, a cubic not-a-knot (or linear) spline in lambda, applied to ln|D| and the
unwrapped phase (``mode="logphase"``, the default) or to Re D and Im D (``mode="complex"``). Every node is reproduced to
round-off. Near the threshold the phase axis needs the finer grid: for a thin argon jet (record
``harmonic_sources_from_tables``) a table of 65 intensities x 16 phases puts H11 and H13 4.6 and 5.5 % from the
time-resolved sources (H15-H41 within 1.4 %), one of 65 x 32 phases every order within 0.7 %; doubling the intensities
changes nothing there.

**Robust phase.**  Along each line of nodes the phase is unwrapped (Itoh, Appl. Opt. 21, 2470 (1982)) outwards from the
node of largest amplitude, and a *dip node* -- an interior node whose amplitude is below ``dip`` (0.1) times the smaller
of its two neighbours, or zero -- is never a link of the chain: the node after it is unwrapped against the last node
before it.  In the splines of ln|D| and of the phase a dip node takes the values interpolated linearly from its
neighbours, and the two intervals on either side of it take the complex interpolant of D instead, which passes through
a zero of the amplitude without the singularity of the logarithm and the jump of the phase.  Both interpolants
reproduce every node, so the result stays continuous; a spline through the true log-amplitude of an isolated deep dip
would ring into the neighbouring intervals.

**Interpolation error.**  :func:`interpolation_error` refits each axis without one node (leave-one-out, the
cross-validation of Rippa, Adv. Comput. Math. 11, 193 (1999)) or with every other node, and compares the refit with the
nodes left out: the error of the table where its spacing is doubled.  A cubic spline converges as h^4 (Hall and Meyer,
J. Approx. Theory 16, 105 (1976)), so for smooth data the table's own error between the nodes is smaller by about
2^4 = 16: the estimate is conservative by design, and more so at the end nodes, where the refit extrapolates.
:meth:`ResponseTable.error_at` carries it to any point as the largest estimate of the surrounding nodes.  The margin
holds where the table resolves the response (relative estimates well below one).  Where they approach one, the
estimate is an order of magnitude only.  An example is argon's short orbits on 9 nodes from 1e14 to 3e14 W/cm^2 (4
cycles at 800 nm), where the plateau orders pass through the cutoffs of the half-cycles: one held-out point of H31 erred
by 1.04 times its estimate (a relative error of 2).  On 17 nodes the held-out errors stay below 0.37 of it (median
0.08).

**Focal average.**  :func:`focal_average` returns sum_k w_k |D_q(I_k)|^2 over the nodes and weights of
:func:`ensembles.core.focal_volume` (the fractions of the interaction volume, which add in intensity), nodes below the
table counting zero as in harmonic_rz, with the bound sum_k w_k (2 |D_k| e_k + e_k^2) from the interpolation errors e_k.

**Grids and files.**  :meth:`ResponseTable.from_grid` reads the grid of single_atom_grid (amplitudes only: the grid has
no phase) and :meth:`ResponseTable.to_grid` writes one back; :meth:`ResponseTable.save` and :meth:`ResponseTable.load`
use an npz file with the metadata as JSON.  Every sum runs in numpy's own loops (``einsum``, no BLAS), so the results
do not depend on the number of threads.

The adapters: :func:`sfa_response` (the Lewenstein model of :mod:`semiclassical.sfa`; Lewenstein, Balcou, Ivanov,
L'Huillier and Corkum, PRA 49, 2117 (1994)), :func:`tdse1d_response` (:class:`media.tdse1d.TDSEAtom1D`) and
:func:`medium_response` (any medium whose ``response`` takes ``field_fn`` and returns the record).

Closed-form checks (``tests/test_response_table.py``): the SFA's own amplitude at its sampling frequencies and the
zero-padded transform at the integer orders; D(phi + pi) = -D(phi) for the SFA and the soft-core atom, at the nodes and
between them; every node reproduced; the h^4 convergence of the interpolant on a closed-form response; held-out
intensities of the SFA within the table's own estimate; the focal average equal to the direct sum at the nodes, and
within its bound between them; the band yields of harmonic_rz; save and load, and the grid round trip, bit for bit.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from ..utils.units import AU_INTENSITY_W_CM2, wavelength_nm_to_omega_au

__all__ = ["ResponseTable", "interpolation_error", "focal_average", "sfa_response", "tdse1d_response",
           "medium_response", "windowed_coefficients", "merged_spectrum", "CONVENTION"]

#: the definition of the stored amplitude (module docstring), kept in every table's metadata
CONVENTION = ("D_q = dt sum_n a(t_n) w(t_n) exp(+i q omega (t_n - t_c)): the coefficient of exp(-i q omega t) in the "
              "emitted field; a the dipole acceleration (the current's derivative for a cell), w the Hann window over "
              "the record, t_c the envelope peak; atomic units")
_TWO_PI = 2.0 * np.pi
_TINY = float(np.finfo(float).tiny)
_AXES = ("intensity", "cep", "wavelength")


# ------------------------------------------------------------------------------------------------ coefficients
def _derivative_factor(Omega: np.ndarray, kind: str) -> np.ndarray:
    """The factor that turns the transform of the signal into that of the acceleration (exp(+i Omega t) convention)."""
    if kind == "acceleration":
        return np.ones_like(Omega, dtype=complex)
    if kind == "dipole":
        return -(Omega**2) + 0j
    if kind == "current":
        return -1j * Omega
    raise ValueError("kind must be 'acceleration', 'dipole' or 'current'")


def _hann(t: np.ndarray) -> np.ndarray:
    return np.asarray(np.sin(np.pi * (t - t[0]) / (t[-1] - t[0])) ** 2)


def windowed_coefficients(t: Any, signal: Any, omega: float, orders: Any, *, t_center: float,
                          kind: str = "acceleration") -> np.ndarray:
    """D at the harmonic orders ``orders`` of ``omega`` (a.u.) from a real signal on the uniform samples ``t`` (a.u.):
    dt sum_n s(t_n) w(t_n) exp[i Omega (t_n - t_center)], Omega = q omega, with the Hann window w over the record, times
    1 (``kind="acceleration"``), -Omega^2 (``"dipole"``: the transform of its second derivative) or -i Omega
    (``"current"``: of its first derivative).  Returns complex amplitudes in the table's convention (module
    docstring)."""
    t = np.asarray(t, float)
    s = np.asarray(signal, float)
    Om = np.asarray(orders, float).ravel() * float(omega)
    ph = np.exp(1j * np.outer(Om, t - float(t_center)))
    return np.asarray(_derivative_factor(Om, kind) * (t[1] - t[0]) * np.einsum("qn,n->q", ph, s * _hann(t)))


def merged_spectrum(t: Any, signal: Any, omega: float, *, t_center: float,
                    kind: str = "acceleration") -> tuple[Any, ...]:
    """The coefficients of :func:`windowed_coefficients` on the positive FFT frequencies of the record and at every
    integer order up to the largest of them, sorted by order (an integer order that is also an FFT frequency appears
    once).  The FFT values are conj(rfft(s w)) dt exp[i Omega (t_0 - t_center)] times the factor of ``kind``.  Returns
    (orders, complex amplitudes): the response format of :meth:`ResponseTable.build`."""
    t = np.asarray(t, float)
    s = np.asarray(signal, float)
    dt = t[1] - t[0]
    Om = np.fft.rfftfreq(t.size, dt) * _TWO_PI
    X = np.fft.rfft(s * _hann(t)) * dt
    Dk = _derivative_factor(Om, kind) * np.conj(X) * np.exp(1j * Om * (t[0] - float(t_center)))
    h = Om / float(omega)
    keep = h > 0
    h, Dk = h[keep], Dk[keep]
    q = np.arange(1.0, np.floor(float(np.max(h))) + 1.0) if h.size else np.zeros(0)
    if q.size:
        dup = np.abs(h - np.rint(h)) <= 1e-9 * np.maximum(1.0, h)
        h, Dk = h[~dup], Dk[~dup]
    axis = np.concatenate([h, q])
    vals = np.concatenate([Dk, windowed_coefficients(t, s, omega, q, t_center=t_center, kind=kind)])
    o = np.argsort(axis, kind="stable")
    return axis[o], vals[o]


def _read(axis: Any, spec: Any, orders: np.ndarray, read: str) -> np.ndarray:
    """The amplitude of each order from a sampled spectrum: ``"exact"`` (the sample at the order; between samples the
    complex linear interpolation of its two neighbours), ``"peak"`` (the sample of largest modulus with |h - q| < 1/2)
    or ``"band"`` (sqrt of the trapezoid of |S|^2 over [q - 1/2, q + 1/2), with the phase of the exact value)."""
    h = np.asarray(axis, float).ravel()
    S = np.asarray(spec, complex).ravel()
    o = np.argsort(h, kind="stable")
    h, S = h[o], S[o]
    q = np.asarray(orders, float)
    if read == "peak":
        out = np.full(q.size, np.nan + 0j)
        for i, qq in enumerate(q):
            m = (h > qq - 0.5) & (h < qq + 0.5)
            if m.any():
                out[i] = S[m][int(np.argmax(np.abs(S[m])))]
        return out
    if read not in ("exact", "band"):
        raise ValueError("read must be 'exact', 'peak' or 'band'")
    iu = np.clip(np.searchsorted(h, q), 0, h.size - 1)
    il = np.clip(iu - 1, 0, h.size - 1)
    tol = 1e-9 * np.maximum(1.0, np.abs(q))
    hit_u, hit_l = np.abs(h[iu] - q) <= tol, np.abs(h[il] - q) <= tol
    lin = np.interp(q, h, S.real) + 1j * np.interp(q, h, S.imag)
    inside = (q >= h[0]) & (q <= h[-1])
    val = np.where(hit_u, S[iu], np.where(hit_l, S[il], np.where(inside, lin, np.nan + 0j)))
    if read == "exact":
        return val
    out = np.zeros(q.size, complex)
    for k, qq in enumerate(q):
        m = (h >= qq - 0.5) & (h < qq + 0.5)
        Y = float(np.trapezoid(np.abs(S[m]) ** 2, h[m])) if m.sum() > 1 else 0.0
        out[k] = np.sqrt(Y) * (np.exp(1j * np.angle(val[k])) if np.isfinite(val[k]) and val[k] != 0 else 1.0)
    return out


# ------------------------------------------------------------------------------------------------ one-axis machinery
def _weights(x: np.ndarray, xe: np.ndarray, kind: str) -> np.ndarray:
    """Cardinal weights (len(xe), len(x)) of a linear interpolant on the nodes x at the points xe: ``"cubic"``
    (not-a-knot spline, its end polynomials beyond the nodes), ``"linear"`` or ``"periodic"`` (periodic cubic spline of
    period 2 pi; xe in [x_0, x_0 + 2 pi))."""
    n = x.size
    if n == 1:
        return np.ones((xe.size, 1))
    if kind == "periodic":
        xx = np.append(x, x[0] + _TWO_PI)
        return np.asarray(CubicSpline(xx, np.vstack([np.eye(n), np.eye(n)[:1]]), bc_type="periodic")(xe), float)
    if kind == "linear" or n == 2:
        s = np.clip(np.searchsorted(x, xe, side="right") - 1, 0, n - 2)
        f = (xe - x[s]) / (x[s + 1] - x[s])
        W = np.zeros((xe.size, n))
        r = np.arange(xe.size)
        W[r, s] = 1.0 - f
        W[r, s + 1] = f
        return W
    if kind != "cubic":
        raise ValueError("kind must be 'cubic', 'linear' or 'periodic'")
    return np.asarray(CubicSpline(x, np.eye(n), bc_type="not-a-knot")(xe), float)


def _interval(x: np.ndarray, xe: np.ndarray, periodic: bool) -> np.ndarray:
    n = x.size
    if n == 1:
        return np.zeros(xe.size, int)
    s = np.searchsorted(x, xe, side="right") - 1
    return np.clip(s, 0, n - 1) if periodic else np.clip(s, 0, n - 2)


def _fill(v: np.ndarray, dm: np.ndarray, x: np.ndarray, periodic: bool) -> np.ndarray:
    """v at the dip nodes (mask dm) replaced by the linear interpolation, in x, of the nearest other nodes (the nearest
    one beyond the last); rows are lines, periodic lines of period 2 pi."""
    if not dm.any():
        return v
    n = x.size
    if periodic:
        vt = np.concatenate([v, v, v], axis=1)
        mt = np.concatenate([dm, dm, dm], axis=1)
        return _fill(vt, mt, np.concatenate([x - _TWO_PI, x, x + _TWO_PI]), False)[:, n:2 * n]
    idx = np.arange(n)
    prev = np.maximum.accumulate(np.where(dm, -1, idx[None, :]), axis=1)
    nxt = np.minimum.accumulate(np.where(dm, n, idx[None, :])[:, ::-1], axis=1)[:, ::-1]
    hp, hn = prev >= 0, nxt < n
    pp, nn = np.clip(prev, 0, n - 1), np.clip(nxt, 0, n - 1)
    rows = np.arange(v.shape[0])[:, None]
    vp, vn, xp, xn = v[rows, pp], v[rows, nn], x[pp], x[nn]
    both = hp & hn & (xn > xp)
    f = np.where(both, (x[None, :] - xp) / np.where(both, xn - xp, 1.0), 0.0)
    filled = np.where(both, vp + f * (vn - vp), np.where(hp, vp, vn))
    return np.where(dm, filled, v)


def _channels(Z: np.ndarray, x: np.ndarray, periodic: bool, dip: float) -> tuple[Any, ...]:
    """The data of the log-amplitude and phase splines along lines of nodes (rows of Z): ln|Z| and the phase unwrapped
    past the dip nodes, both filled in linearly at the dip nodes; for periodic lines the phase less its winding w times
    the walk coordinate.  Returns (ln|Z|, phase, w, the reference coordinate, the dip mask)."""
    a = np.abs(Z)
    th = np.angle(Z)
    M, n = a.shape
    rows = np.arange(M)
    dm = a < _TINY
    if n >= 3:
        if periodic:
            dm |= a < dip * np.minimum(np.roll(a, 1, axis=1), np.roll(a, -1, axis=1))
        else:
            dm[:, 1:-1] |= a[:, 1:-1] < dip * np.minimum(a[:, :-2], a[:, 2:])
    r = np.argmax(a, axis=1)
    dm[rows, r] = False                                          # the reference is never a dip
    L = np.log(np.maximum(a, _TINY))
    phi = th.copy()
    w = np.zeros(M)
    if periodic:                                                 # once around the circle from the reference
        last = th[rows, r].copy()
        for k in range(1, n):
            p = (r + k) % n
            t = th[rows, p]
            new = t + _TWO_PI * np.round((last - t) / _TWO_PI)
            phi[rows, p] = new
            last = np.where(dm[rows, p], last, new)
        w = np.round((last - th[rows, r]) / _TWO_PI)            # the closing link back to the reference
        xi = np.where(np.arange(n)[None, :] >= r[:, None], x[None, :], x[None, :] + _TWO_PI)
        P = phi - w[:, None] * (xi - x[r][:, None])
        return _fill(L, dm, x, True), _fill(P, dm, x, True), w, x[r], dm
    last_f, last_b = th[rows, r].copy(), th[rows, r].copy()
    for k in range(1, n):                                        # outwards from the reference, past the dip nodes
        for p, last in ((r + k, last_f), (r - k, last_b)):
            ok = (p >= 0) & (p < n)
            if not ok.any():
                continue
            i, pk = rows[ok], p[ok]
            t = th[i, pk]
            new = t + _TWO_PI * np.round((last[i] - t) / _TWO_PI)
            phi[i, pk] = new
            last[i] = np.where(dm[i, pk], last[i], new)
    return _fill(L, dm, x, False), _fill(phi, dm, x, False), w, x[r], dm


def _axis_pass(Z: np.ndarray, x: np.ndarray, xe: np.ndarray, W: np.ndarray, s: np.ndarray, mode: str, dip: float,
               periodic: bool, chan: Optional[tuple[Any, ...]] = None) -> tuple[Any, ...]:
    """Interpolate the complex lines Z (B, M, n) on the nodes x at the points xe (E,) with the cardinal weights W (E, n)
    and the intervals s (E,): B = 1, the same lines for every point; B = E, lines of their own.  Returns (E, M) and the
    channels (cached by the caller when B = 1)."""
    B, M, n = Z.shape
    cx = np.einsum("en,mn->em", W, Z[0]) if B == 1 else np.einsum("en,emn->em", W, Z)
    if mode == "complex" or n == 1:
        return cx, chan
    if chan is None:
        L, P, w, xr, dm = _channels(Z.reshape(B * M, n), x, periodic, dip)
        chan = (L.reshape(B, M, n), P.reshape(B, M, n), w.reshape(B, M), xr.reshape(B, M), dm.reshape(B, M, n))
    L, P, w, xr, dm = chan
    if B == 1:
        Lv, Pv = np.einsum("en,mn->em", W, L[0]), np.einsum("en,mn->em", W, P[0])
    else:
        Lv, Pv = np.einsum("en,emn->em", W, L), np.einsum("en,emn->em", W, P)
    if periodic:
        Pv = Pv + w * np.mod(xe[:, None] - xr, _TWO_PI)
    with np.errstate(over="ignore", invalid="ignore"):
        lp = np.exp(Lv + 1j * Pv)
    s2 = (s + 1) % n if periodic else s + 1
    if B == 1:
        flag = dm[0][:, s].T | dm[0][:, s2].T
    else:
        e = np.arange(xe.size)[:, None]
        m = np.arange(M)[None, :]
        flag = dm[e, m, s[:, None]] | dm[e, m, s2[:, None]]
    return np.where(flag, cx, lp), chan


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


# ------------------------------------------------------------------------------------------------ the table
class ResponseTable:
    """Complex harmonic amplitudes D[order, intensity, cep, wavelength] of one emitter (module docstring).

    ``orders`` are harmonic orders; ``intensities`` peak intensities (W/cm^2, increasing; log-spaced is natural),
    ``ceps`` carrier-envelope phases (rad, increasing, spanning less than 2 pi; periodic) and ``wavelengths`` (nm,
    increasing).  An axis with a single node is absent: the table holds that value only.  ``meta`` (JSON-able) records
    the medium, the model, the pulse (cycles, samples per cycle, envelope) and the library version; ``extras`` holds
    real numbers per node (shape (n_I, n_cep, n_lambda), e.g. ``eta_peak``); ``dense`` the sampled power spectra per
    node (``"harmonics"`` and arrays of shape (n_I, n_cep, n_lambda, n_h)); ``cep_winding`` the integers m_q of the CEP
    de-rotation (default round(q)).  The arrays are not to be changed in place: the evaluation caches the data of its
    splines."""

    def __init__(self, orders: Any, intensities: Any, D: Any, *, ceps: Any = (0.0,), wavelengths: Any = (800.0,),
                 meta: Optional[Mapping[str, Any]] = None, extras: Optional[Mapping[str, Any]] = None,
                 dense: Optional[Mapping[str, Any]] = None, cep_winding: Any = None):
        self.orders = np.array(orders, dtype=float).ravel()
        self.intensities = np.array(intensities, dtype=float).ravel()
        self.ceps = np.array(ceps, dtype=float).ravel()
        self.wavelengths = np.array(wavelengths, dtype=float).ravel()
        self.D = np.array(D, dtype=complex)
        shape = (self.orders.size, self.intensities.size, self.ceps.size, self.wavelengths.size)
        if self.D.shape != shape:
            raise ValueError(f"D has shape {self.D.shape}; the axes give {shape}")
        for name, x in (("intensities", self.intensities), ("wavelengths", self.wavelengths)):
            if x.size == 0 or np.any(x <= 0) or np.any(np.diff(x) <= 0):
                raise ValueError(f"{name} must be positive and increasing")
        if self.ceps.size == 0 or np.any(np.diff(self.ceps) <= 0) or self.ceps[-1] - self.ceps[0] >= _TWO_PI:
            raise ValueError("ceps must be increasing and span less than 2 pi")
        self.cep_winding = (np.rint(self.orders).astype(np.int64) if cep_winding is None
                            else np.array(cep_winding, dtype=np.int64).ravel())
        if self.cep_winding.size != self.orders.size:
            raise ValueError("cep_winding needs one integer per order")
        self.meta: dict[str, Any] = json.loads(json.dumps(_jsonable(dict(meta or {}))))
        node = shape[1:]
        self.extras = {str(k): np.array(v, dtype=float).reshape(node) for k, v in (extras or {}).items()}
        self.dense: Optional[dict[str, np.ndarray]] = None
        if dense is not None:
            h = np.array(dense["harmonics"], dtype=float).ravel()
            self.dense = {"harmonics": h}
            for k, v in dense.items():
                if k != "harmonics":
                    self.dense[str(k)] = np.array(v, dtype=float).reshape(node + (h.size,))
        self._cache: dict[Any, Any] = {}

    def __repr__(self) -> str:
        return (f"ResponseTable(orders {self.orders.size}, intensities {self.intensities.size}, ceps {self.ceps.size}, "
                f"wavelengths {self.wavelengths.size}, medium {self.meta.get('medium')!r})")

    @property
    def shape(self) -> tuple[Any, ...]:
        return tuple(self.D.shape)

    @property
    def axes_present(self) -> tuple[Any, ...]:
        """The interpolated axes (more than one node)."""
        return tuple(a for a, x in zip(_AXES, (self.intensities, self.ceps, self.wavelengths)) if x.size > 1)

    # ----------------------------------------------------------------------------------------------- building
    @classmethod
    def build(cls, response: Callable[..., Any], intensities: Sequence[float], ceps: Sequence[float] = (0.0,),
              wavelengths: Sequence[float] = (800.0,), orders: Optional[Sequence[float]] = None, *, read: str = "exact",
              keep_spectra: bool = False, **meta: Any) -> "ResponseTable":
        """The table of ``response(I, cep, wavelength) -> (orders_axis, complex spectrum[, extras])`` on the grid
        (intensities in W/cm^2, ceps in rad, wavelengths in nm).  The spectrum is in the table's convention (module
        docstring), as the adapters return it; ``extras`` is a dict of real numbers per node.  ``orders`` default to the
        odd orders below the top of the first spectrum.  ``read`` = ``"exact"`` (the coefficient at q omega, the
        default: smooth in the drive), ``"peak"`` or ``"band"`` (see :func:`_read`).  ``keep_spectra`` keeps |S|^2 on
        the response's axis per node (for :meth:`to_grid`).  Keyword arguments are metadata, over the adapter's own."""
        I = np.array(intensities, dtype=float).ravel()
        C = np.array(ceps, dtype=float).ravel()
        lam = np.array(wavelengths, dtype=float).ravel()
        if read not in ("exact", "peak", "band"):
            raise ValueError("read must be 'exact', 'peak' or 'band'")
        q: Optional[np.ndarray] = None if orders is None else np.array(orders, dtype=float).ravel()
        D: Optional[np.ndarray] = None
        extras: dict[str, np.ndarray] = {}
        h0: Optional[np.ndarray] = None
        dense: Optional[np.ndarray] = None
        node = (I.size, C.size, lam.size)
        for k, wl in enumerate(lam):
            for j, c in enumerate(C):
                for i, inten in enumerate(I):
                    res = response(float(inten), float(c), float(wl))
                    axis, spec = np.asarray(res[0], float).ravel(), np.asarray(res[1], complex).ravel()
                    ex = res[2] if len(res) > 2 and res[2] is not None else {}
                    if D is None:
                        if q is None:
                            q = np.arange(1.0, np.floor(axis.max() - 0.5) + 1.0, 2.0)
                        D = np.zeros((q.size,) + node, complex)
                        if keep_spectra:
                            h0 = np.sort(axis)
                            dense = np.zeros(node + (h0.size,))
                    assert q is not None
                    D[:, i, j, k] = _read(axis, spec, q, read)
                    for name, v in ex.items():
                        extras.setdefault(str(name), np.full(node, np.nan))[i, j, k] = float(v)
                    if dense is not None and h0 is not None:
                        o = np.argsort(axis, kind="stable")
                        p = np.abs(spec[o]) ** 2
                        same = np.array_equal(axis[o], h0)
                        dense[i, j, k] = p if same else np.interp(h0, axis[o], p, left=0.0, right=0.0)
        assert D is not None and q is not None
        missing = ~np.isfinite(D).all(axis=(1, 2, 3))
        if missing.any():
            raise ValueError(f"orders {q[missing].tolist()} have no value in the response (outside its axis, or no "
                             "sample within half an order for read='peak')")
        from .. import __version__
        md: dict[str, Any] = {"medium": None, "model": None, "n_cycles": None, "pts_per_cycle": None, "envelope": None}
        md.update(getattr(response, "meta", None) or {})
        md.update(meta)
        md.update({"library_version": __version__, "read": read, "convention": CONVENTION,
                   "time_origin": "envelope peak", "cep_convention": "carrier phase at the envelope peak"})
        return cls(q, I, D, ceps=C, wavelengths=lam, meta=md, extras=extras,
                   dense=None if dense is None else {"harmonics": h0, "spectrum": dense})

    # ----------------------------------------------------------------------------------------------- evaluation
    def _points(self, intensity: Any, cep: Any, wavelength: Any, outside: str) -> tuple[Any, ...]:
        """Broadcast and check the query; returns the flat coordinates, the rows outside the table and the shape."""
        if outside not in ("raise", "nan", "clip", "extrapolate"):
            raise ValueError("outside must be 'raise', 'nan', 'clip' or 'extrapolate'")
        vals = [None if v is None else np.asarray(v, float) for v in (intensity, cep, wavelength)]
        if vals[0] is None:
            if self.intensities.size > 1:
                raise ValueError("give the intensity")
            vals[0] = np.asarray(self.intensities[0])
        shape = np.broadcast_shapes(*[v.shape for v in vals if v is not None])
        E = int(np.prod(shape)) if shape else 1
        bad = np.zeros(E, bool)
        out = []
        for name, x, v in zip(_AXES, (self.intensities, self.ceps, self.wavelengths), vals):
            if v is None:
                if x.size > 1:
                    raise ValueError(f"the table has {x.size} {name} nodes: give the {name}")
                out.append(np.full(E, x[0]))
                continue
            u = np.broadcast_to(v, shape).ravel().astype(float)
            if name == "cep":
                off = np.abs(np.angle(np.exp(1j * (u - x[0])))) > 1e-9 if x.size == 1 else np.zeros(E, bool)
            else:
                lo, hi = x[0] * (1 - 1e-12), x[-1] * (1 + 1e-12)
                off = (u < lo) | (u > hi)
            if off.any():
                if outside == "raise":
                    raise ValueError(f"{name} outside the table ({x[0]:g} to {x[-1]:g})")
                if outside == "nan":
                    bad |= off
                if outside in ("nan", "clip"):
                    u = np.where(off, np.clip(u, x[0], x[-1]), u) if name != "cep" else np.where(off, x[0], u)
            out.append(u)
        return out[0], out[1], out[2], bad, shape

    def _derotated(self) -> np.ndarray:
        if "G" not in self._cache:
            rot = np.exp(1j * self.cep_winding[:, None] * self.ceps[None, :])
            self._cache["G"] = self.D * rot[:, None, :, None]
        return np.asarray(self._cache["G"])

    def __call__(self, intensity: Any, cep: Any = None, wavelength: Any = None, *, mode: str = "logphase",
                 dip: float = 0.1, outside: str = "raise", wavelength_kind: str = "cubic",
                 intensity_kind: str = "cubic") -> np.ndarray:
        """The interpolated amplitudes at peak intensity ``intensity`` (W/cm^2), ``cep`` (rad) and ``wavelength`` (nm),
        broadcast together; shape (..., n_orders).  ``mode`` ``"logphase"`` or ``"complex"``; ``dip`` the dip ratio of
        the robust phase (module docstring); ``outside`` what a point beyond the intensity or wavelength nodes (or away
        from a single CEP node) gives: ``"raise"``, ``"nan"``, ``"clip"`` (the end node) or ``"extrapolate"`` (the end
        polynomials; a single CEP node is carried by its factor exp(-i m_q phi)); ``wavelength_kind`` and
        ``intensity_kind`` ``"cubic"`` or ``"linear"`` (linear in ln I: in log-phase mode the log-log interpolation of
        :func:`propagation.macroscopic_bsv._interp_log`)."""
        if mode not in ("logphase", "complex"):
            raise ValueError("mode must be 'logphase' or 'complex'")
        if not 0.0 < dip <= 1.0:
            raise ValueError("dip must lie in (0, 1]")
        I, c, lam, bad, shape = self._points(intensity, cep, wavelength, outside)
        nq, nI, nc, nl = self.D.shape
        out = np.empty((I.size, nq), complex)
        step = max(1, 4_000_000 // max(1, nq * nc * nl * max(nI, 1)))
        for a in range(0, I.size, step):
            b = min(I.size, a + step)
            out[a:b] = self._evaluate(I[a:b], c[a:b], lam[a:b], mode, float(dip), wavelength_kind, intensity_kind)
        out[bad] = np.nan
        return np.asarray(out.reshape(shape + (nq,)))

    def _evaluate(self, I: np.ndarray, c: np.ndarray, lam: np.ndarray, mode: str, dip: float, wkind: str,
                  ikind: str) -> np.ndarray:
        nq, nI, nc, nl = self.D.shape
        E = I.size
        G = self._derotated()
        # intensity: cubic not-a-knot (or linear) in ln I, the same lines for every point
        xI = np.log(self.intensities)
        xe = np.log(I)
        if nI > 1:
            key = ("intensity", mode, dip)
            Z = G.transpose(0, 2, 3, 1).reshape(1, nq * nc * nl, nI)
            V, chan = _axis_pass(Z, xI, xe, _weights(xI, xe, ikind), _interval(xI, xe, False), mode, dip, False,
                                 self._cache.get(key))
            if chan is not None:
                self._cache[key] = chan
            V = V.reshape(E, nq, nc, nl)
        else:
            V = np.broadcast_to(G[:, 0][None], (E, nq, nc, nl))
        # carrier-envelope phase: periodic cubic spline of the de-rotated amplitude
        if nc > 1:
            ce = self.ceps[0] + np.mod(c - self.ceps[0], _TWO_PI)
            Z = V.transpose(0, 1, 3, 2).reshape(E, nq * nl, nc)
            V, _ = _axis_pass(Z, self.ceps, ce, _weights(self.ceps, ce, "periodic"), _interval(self.ceps, ce, True),
                              mode, dip, True)
            V = V.reshape(E, nq, nl)
        else:
            V = V[:, :, 0, :]
        # wavelength
        if nl > 1:
            V, _ = _axis_pass(np.ascontiguousarray(V), self.wavelengths, lam, _weights(self.wavelengths, lam, wkind),
                              _interval(self.wavelengths, lam, False), mode, dip, False)
        else:
            V = V[:, :, 0]
        return np.asarray(V * np.exp(-1j * np.outer(c, self.cep_winding)))

    def error_at(self, error: Any, intensity: Any, cep: Any = None, wavelength: Any = None) -> np.ndarray:
        """An error estimate of :func:`interpolation_error` (its dict, or an array shaped like D) carried to the points:
        the largest estimate of the nodes that bracket each point on every axis (shape (..., n_orders))."""
        e = np.asarray(error["absolute"] if isinstance(error, Mapping) else error, float)
        I, c, lam, _, shape = self._points(intensity, cep, wavelength, "clip")
        brackets = []
        for x, v, periodic in ((np.log(self.intensities), np.log(I), False), (self.ceps, c, True),
                               (self.wavelengths, lam, False)):
            if x.size == 1:
                z = np.zeros(v.size, int)
                brackets.append((z, z))
                continue
            vv = x[0] + np.mod(v - x[0], _TWO_PI) if periodic else v
            s = _interval(x, vv, periodic)
            brackets.append((s, (s + 1) % x.size if periodic else s + 1))
        best = np.zeros((self.orders.size, I.size))
        for i in brackets[0]:
            for j in brackets[1]:
                for k in brackets[2]:
                    best = np.maximum(best, e[:, i, j, k])
        return np.asarray(best.T.reshape(shape + (self.orders.size,)))

    def _subset(self, axis: str, keep: Sequence[int]) -> "ResponseTable":
        """The table restricted to the nodes ``keep`` of ``axis`` (no extras or dense spectra)."""
        idx: list[Any] = [slice(None)] * 4
        ax = _AXES.index(axis)
        idx[ax + 1] = np.asarray(keep, int)
        x = [self.intensities, self.ceps, self.wavelengths]
        x[ax] = x[ax][np.asarray(keep, int)]
        return ResponseTable(self.orders, x[0], self.D[tuple(idx)], ceps=x[1], wavelengths=x[2], meta=self.meta,
                             cep_winding=self.cep_winding)

    def _node_index(self, axis: str, value: Any) -> int:
        x = {"cep": self.ceps, "wavelength": self.wavelengths, "intensity": self.intensities}[axis]
        if value is None:
            if x.size > 1:
                raise ValueError(f"the table has {x.size} {axis} nodes: give one of them")
            return 0
        d = np.abs(np.angle(np.exp(1j * (x - float(value))))) if axis == "cep" else np.abs(x / float(value) - 1.0)
        i = int(np.argmin(d))
        if d[i] > 1e-9:
            raise ValueError(f"{value} is not a {axis} node of the table")
        return i

    # ----------------------------------------------------------------------------------------------- grids
    @classmethod
    def from_grid(cls, grid: Mapping[str, Any], orders: Optional[Sequence[float]] = None, *,
                  value: str = "band") -> "ResponseTable":
        """A table from the grid of :func:`propagation.macroscopic_bsv.single_atom_grid` (the input of
        :func:`propagation.harmonic_rz.macroscopic_hhg`): ``value="band"`` takes |D_q|^2 = the band integral over
        [q - 1/2, q + 1/2) that macroscopic_hhg uses (``_band_yields``), ``"exact"`` the spectrum interpolated linearly
        at the order.  The grid has |D|^2 only: the phase is absent (zero; ``meta["phase"] = "absent"``), the CEP is the
        grid's (0) and the wavelength 45.5633525/omega nm.  The dense spectra, the per-intensity arrays (``eta_peak``,
        ``eta_end``) and the scalars are kept, so that :meth:`to_grid` returns the grid unchanged."""
        I = np.array(grid["intensities"], dtype=float).ravel()
        h = np.asarray(grid["harmonics"], float).ravel()
        S = np.asarray(grid["spectra"], float)
        q = (np.arange(1.0, np.floor(float(np.max(h)) - 0.5) + 1.0, 2.0) if orders is None
             else np.asarray(orders, float).ravel())
        if value == "band":
            B = np.zeros((q.size, I.size))
            for j, qq in enumerate(q):
                m = (h >= qq - 0.5) & (h < qq + 0.5)
                B[j] = np.trapezoid(S[:, m], h[m], axis=1) if m.sum() > 1 else 0.0
        elif value == "exact":
            B = np.array([np.interp(q, h, row) for row in S]).T
        else:
            raise ValueError("value must be 'band' or 'exact'")
        D = np.sqrt(np.maximum(B, 0.0))[:, :, None, None]
        extras, dense, scalars, dropped = {}, {"harmonics": h, "spectrum": S[:, None, None, :]}, {}, []
        for key, v in grid.items():
            if key in ("intensities", "harmonics", "spectra"):
                continue
            arr = np.asarray(v) if not isinstance(v, (str, type(None))) else None
            if arr is not None and arr.ndim == 1 and arr.size == I.size and arr.dtype.kind in "fiu":
                extras[key] = arr.astype(float)[:, None, None]
            elif arr is not None and arr.ndim == 2 and arr.shape == S.shape:
                dense[key] = arr.astype(float)[:, None, None, :]
            elif arr is None or arr.ndim == 0:
                scalars[key] = _jsonable(v)
            else:
                dropped.append(key)
        omega = float(grid.get("omega", 0.057))
        meta = {"source": "single_atom_grid", "value": value, "phase": "absent", "medium": grid.get("medium", "SFA"),
                "model": "single_atom_grid", "n_cycles": grid.get("n_cycles"), "Ip": grid.get("Ip"),
                "rate_model": grid.get("rate_model"), "grid_scalars": scalars, "grid_keys": list(grid.keys()),
                "grid_dropped": dropped, "convention": "|D_q| from the grid's |D|^2 (no phase)"}
        return cls(q, I, D, ceps=(0.0,), wavelengths=(wavelength_nm_to_omega_au(1.0) / omega,), meta=meta,
                   extras=extras, dense=dense)

    def to_grid(self, cep: Optional[float] = None, wavelength: Optional[float] = None, *,
                sparse: bool = False) -> dict[str, Any]:
        """The grid of single_atom_grid at one CEP and wavelength node: ``intensities``, ``harmonics`` and ``spectra``
        (the dense spectra kept by :meth:`build` or :meth:`from_grid`; with ``sparse`` and none kept, the orders and
        |D_q|^2), the extras (``eta_peak``, ``eta_end``) and the scalars (``Ip``, ``omega``, ``n_cycles``,
        ``rate_model``).  Lost: the phase, the other CEP and wavelength nodes; a sparse grid serves the readers of
        single columns (correlations.jet, quantum_phase_matching, macroscopic_spectrum) but not the band integrals of
        harmonic_rz, which need several samples per band."""
        j, k = self._node_index("cep", cep), self._node_index("wavelength", wavelength)
        g: dict[str, Any] = {"intensities": self.intensities.copy()}
        if self.dense is not None:
            g["harmonics"] = self.dense["harmonics"].copy()
            for name, arr in self.dense.items():
                if name != "harmonics":
                    g["spectra" if name == "spectrum" else name] = np.array(arr[:, j, k, :])
        elif sparse:
            g["harmonics"] = self.orders.copy()
            g["spectra"] = np.abs(self.D[:, :, j, k].T) ** 2
        else:
            raise ValueError("the table keeps no dense spectra (build with keep_spectra=True), or pass sparse=True")
        for name, arr in self.extras.items():
            g[name] = np.array(arr[:, j, k])
        if "grid_scalars" in self.meta:
            g.update(self.meta["grid_scalars"])
        else:
            g["Ip"] = self.meta.get("Ip")
            g["omega"] = wavelength_nm_to_omega_au(float(self.wavelengths[k]))
            g["n_cycles"] = self.meta.get("n_cycles")
            g["rate_model"] = self.meta.get("rate_model")
            g["medium"] = self.meta.get("medium")
        order = self.meta.get("grid_keys")
        if order:
            g = {key: g[key] for key in order if key in g} | {key: v for key, v in g.items() if key not in order}
        return g

    # ----------------------------------------------------------------------------------------------- files
    def save(self, path: Any) -> None:
        """Write the table to an npz file (arrays as stored, the metadata as JSON): :meth:`load` returns it bit for
        bit."""
        arrays: dict[str, Any] = {"orders": self.orders, "intensities": self.intensities, "ceps": self.ceps,
                                  "wavelengths": self.wavelengths, "D": self.D, "cep_winding": self.cep_winding,
                                  "meta_json": np.array(json.dumps(self.meta, sort_keys=True))}
        for name, arr in self.extras.items():
            arrays["extras__" + name] = arr
        if self.dense is not None:
            for name, arr in self.dense.items():
                arrays["dense__" + name] = arr
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Any) -> "ResponseTable":
        """Read a table written by :meth:`save` (no pickled objects)."""
        with np.load(path, allow_pickle=False) as f:
            extras = {k[len("extras__"):]: f[k] for k in f.files if k.startswith("extras__")}
            dense = {k[len("dense__"):]: f[k] for k in f.files if k.startswith("dense__")} or None
            return cls(f["orders"], f["intensities"], f["D"], ceps=f["ceps"], wavelengths=f["wavelengths"],
                       meta=json.loads(str(f["meta_json"])), extras=extras, dense=dense, cep_winding=f["cep_winding"])


# ------------------------------------------------------------------------------------------------ error and averages
def interpolation_error(table: ResponseTable, *, method: str = "loo", mode: str = "logphase", dip: float = 0.1,
                        wavelength_kind: str = "cubic", intensity_kind: str = "cubic") -> dict[str, Any]:
    """The interpolation error of ``table`` per order and node (module docstring): every axis with more than one node is
    refitted without each node (``method="loo"``) or with every other node (``"every_other"``), the other axes at their
    nodes, and the refit is compared with the nodes left out (an extrapolation at the end nodes).  Returns
    ``absolute`` |D_refit - D|, ``amplitude`` |ln|D_refit| - ln|D||, ``phase`` |arg(D_refit / D)| (rad), each summed
    over the axes, ``relative`` (absolute / |D|, which bounds the errors of ln|D| and of the phase to first order: the
    estimate of both), ``per_axis`` and the factor 2^p by which the error of the table between its nodes is smaller for
    smooth data (``spacing_factor``; p = 4 for the cubic splines, 2 for linear)."""
    if method not in ("loo", "every_other"):
        raise ValueError("method must be 'loo' or 'every_other'")
    D = table.D
    totals = {k: np.zeros(D.shape) for k in ("absolute", "amplitude", "phase")}
    per_axis, factor = {}, {}
    nodes = (table.intensities, table.ceps, table.wavelengths)
    for ax, (name, x) in enumerate(zip(_AXES, nodes)):
        n = x.size
        if n < 2:
            continue
        groups = [[i] for i in range(n)] if method == "loo" else [list(range(0, n, 2)), list(range(1, n, 2))]
        R = np.full(D.shape, np.nan + 0j)
        for drop in groups:
            keep = [i for i in range(n) if i not in drop]
            sub = table._subset(name, keep)
            idx = [np.arange(v.size) for v in nodes]
            idx[ax] = np.asarray(drop, int)
            ii, jj, kk = (g.ravel() for g in np.meshgrid(*idx, indexing="ij"))
            vals = sub(table.intensities[ii], table.ceps[jj], table.wavelengths[kk], mode=mode, dip=dip,
                       outside="extrapolate", wavelength_kind=wavelength_kind, intensity_kind=intensity_kind)
            R[:, ii, jj, kk] = vals.T
        aD, aR = np.abs(D), np.abs(R)
        res = {"absolute": np.abs(R - D),
               "amplitude": np.abs(np.log(np.maximum(aR, _TINY)) - np.log(np.maximum(aD, _TINY))),
               "phase": np.abs(np.angle(R * np.conj(D)))}
        per_axis[name] = res
        for key in totals:
            totals[key] = totals[key] + res[key]
        linear = {"intensity": intensity_kind, "wavelength": wavelength_kind}.get(name) == "linear"
        factor[name] = 4.0 if linear else 16.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(D) > 0, totals["absolute"] / np.abs(D), np.inf)
    return {**totals, "relative": rel, "per_axis": per_axis, "spacing_factor": factor, "method": method, "mode": mode}


def focal_average(table: ResponseTable, I_peak: float, geometry: str = "thin", n: int = 24, *,
                  cep: Optional[float] = None, wavelength: Optional[float] = None, i_min_fraction: float = 1e-3,
                  error: Any = None, mode: str = "logphase", n_samples: int = 200000,
                  rng: Optional[np.random.Generator] = None, response: Optional[Callable[..., Any]] = None,
                  read: str = "exact", intensity_kind: str = "cubic") -> dict[str, Any]:
    """The incoherent focal-volume average Y_q = sum_k w_k |D_q(I_k)|^2 with the nodes I_k and weights w_k (summing to
    one) of :func:`ensembles.core.focal_volume` (``geometry`` ``"thin"`` or ``"gaussian_beam"``, ``n`` shells from
    ``i_min_fraction`` I_peak to I_peak, W/cm^2).  Nodes below the table count zero (as in harmonic_rz; their weight is
    ``below_fraction``); the table must reach the peak.  ``error`` (``"auto"`` or a result of
    :func:`interpolation_error`) adds the bound sum_k w_k (2 |D_k| e_k + e_k^2); ``response`` (an adapter) adds the
    direct sum at the same nodes (``direct``), each node read with ``read``.  ``mode`` and ``intensity_kind`` select the
    interpolant (:meth:`ResponseTable.__call__`)."""
    from ..ensembles.core import focal_volume
    ens = focal_volume(int(n), peak=float(I_peak), geometry=geometry, i_min_fraction=float(i_min_fraction),
                       n_samples=int(n_samples), rng=rng)
    I = np.array([float(m["intensity"]) for m in ens.members])
    w = np.asarray(ens.weights, float)
    lo, hi = table.intensities[0], table.intensities[-1]
    if I.max() > hi * (1 + 1e-12):
        raise ValueError(f"the table ends at {hi:.4g} W/cm^2, below the largest focal node {I.max():.4g}")
    inside = I >= lo * (1 - 1e-12)
    nq = table.orders.size
    Dt = np.zeros((I.size, nq), complex)
    if inside.any():
        Dt[inside] = table(I[inside], None if cep is None else np.full(int(inside.sum()), float(cep)),
                           None if wavelength is None else np.full(int(inside.sum()), float(wavelength)), mode=mode,
                           intensity_kind=intensity_kind)
    out = {"orders": table.orders.copy(), "yield": np.einsum("k,kq->q", w, np.abs(Dt) ** 2), "intensities": I,
           "weights": w, "below_fraction": float(w[~inside].sum()), "amplitudes": Dt, "geometry": geometry,
           "peak": float(I_peak)}
    if error is not None:
        err = (interpolation_error(table, mode=mode, intensity_kind=intensity_kind) if isinstance(error, str)
               and error == "auto" else error)
        e = np.zeros((I.size, nq))
        if inside.any():
            e[inside] = table.error_at(err, I[inside], None if cep is None else np.full(int(inside.sum()), float(cep)),
                                       None if wavelength is None else np.full(int(inside.sum()), float(wavelength)))
        out["error"] = np.einsum("k,kq->q", w, 2.0 * np.abs(Dt) * e + e**2)
        out["node_errors"] = e
    if response is not None:
        c0 = float(table.ceps[0]) if cep is None else float(cep)
        l0 = float(table.wavelengths[0]) if wavelength is None else float(wavelength)
        Dd = np.zeros((I.size, nq), complex)
        for kk in np.nonzero(inside)[0]:
            res = response(float(I[kk]), c0, l0)
            Dd[kk] = _read(res[0], res[1], table.orders, read)
        out["direct"] = np.einsum("k,kq->q", w, np.abs(Dd) ** 2)
        out["direct_amplitudes"] = Dd
    return out


# ------------------------------------------------------------------------------------------------ adapters
class _Response:
    """A response function with its metadata (the adapters' return value)."""

    def __init__(self, fn: Callable[..., Any], meta: dict[str, Any]):
        self._fn = fn
        self.meta = meta

    def __call__(self, intensity: float, cep: float, wavelength: float) -> tuple[Any, ...]:
        return tuple(self._fn(intensity, cep, wavelength))


def sfa_response(Ip: float, n_cycles: float = 8.0, *, pts_per_cycle: int = 220, envelope: str = "sin2",
                 depletion: bool = True, rate_model: str = "adk", matrix_element: str = "hydrogenic",
                 trajectories: str = "all", **sfa_kw: Any) -> Callable[..., Any]:
    """The response of :func:`semiclassical.sfa.sfa_dipole_response` (ionization potential ``Ip`` a.u., ``n_cycles``
    cycles of the ``envelope``, ``pts_per_cycle`` samples per cycle; depletion with ``rate_model``) for
    :meth:`ResponseTable.build`: ``(I, cep, wavelength) -> (orders, D, extras)`` on :func:`merged_spectrum` of the
    dipole (``kind="dipole"``), with the SFA's carrier phase set so that ``cep`` is the carrier phase at the envelope
    peak (the SFA's own ``cep`` minus pi n_cycles).  ``trajectories`` ``"short"`` or ``"long"`` weights the excursion
    times with the smooth partition of :func:`semiclassical.sfa.orbit_partition` at the node's field.  Extras: the
    ionization fraction and the ground-state depletion at the middle and the end of the pulse (``eta_peak``,
    ``eta_end``, as single_atom_grid)."""
    from ..semiclassical.sfa import orbit_partition, sfa_dipole_response
    if trajectories not in ("all", "short", "long"):
        raise ValueError("trajectories must be 'all', 'short' or 'long'")

    def fn(intensity: float, cep: float, wavelength: float) -> tuple[Any, ...]:
        omega = wavelength_nm_to_omega_au(float(wavelength))
        E0 = float(np.sqrt(float(intensity) / AU_INTENSITY_W_CM2))
        t_c = 0.5 * float(n_cycles) * _TWO_PI / omega
        kw = dict(sfa_kw)
        if trajectories != "all":
            kw["excursion_weight"] = orbit_partition(omega, Ip=float(Ip), E0=E0)[trajectories]
        r = sfa_dipole_response(E0, omega, float(Ip), n_cycles=float(n_cycles), pts_per_cycle=int(pts_per_cycle),
                                envelope=envelope, depletion=bool(depletion), rate_model=rate_model,
                                matrix_element=matrix_element, cep=float(cep) - omega * t_c, **kw)
        axis, vals = merged_spectrum(np.asarray(r["t"]), np.asarray(r["dipole"]), omega, t_center=t_c, kind="dipole")
        pop = np.asarray(r["survival_amplitude"], float) ** 2
        extras = {"ionization_fraction": float(r["ionization_fraction"]), "eta_peak": float(1 - pop[pop.size // 2]),
                  "eta_end": float(1 - pop[-1])}
        return axis, vals, extras
    meta = {"medium": "atom (single active electron)", "model": "SFA, semiclassical.sfa.sfa_dipole_response",
            "n_cycles": float(n_cycles), "pts_per_cycle": int(pts_per_cycle), "envelope": envelope, "Ip": float(Ip),
            "depletion": bool(depletion), "rate_model": rate_model, "matrix_element": matrix_element,
            "trajectories": trajectories, "signal": "dipole", "window": "hann over the record",
            "sfa_kw": _jsonable(sfa_kw)}
    return _Response(fn, meta)


def medium_response(medium: Any, *, n_cycles: float = 8.0, pts_per_cycle: int = 200, signal: str = "auto",
                    name: Optional[str] = None, **response_kw: Any) -> Callable[..., Any]:
    """The response of any medium whose ``response(E0, omega, n_cycles=, pts_per_cycle=, field_fn=)`` returns the record
    ``t`` with its ``acceleration``, ``current`` or ``dipole`` (``signal``; ``"auto"`` takes them in that order), driven
    by E(t) = E0 sin^2(pi t / tau) cos[omega (t - tau/2) + cep], tau = n_cycles 2 pi/omega: the coefficients of
    :func:`merged_spectrum` with t_c = tau/2 and the medium's own window over its record.  Extras: the medium's scalar
    ``ionization_fraction`` and ``ground_state_depletion``."""
    def fn(intensity: float, cep: float, wavelength: float) -> tuple[Any, ...]:
        omega = wavelength_nm_to_omega_au(float(wavelength))
        E0 = float(np.sqrt(float(intensity) / AU_INTENSITY_W_CM2))
        tau = float(n_cycles) * _TWO_PI / omega

        def field(t: Any) -> np.ndarray:
            t = np.asarray(t, float)
            return np.asarray(E0 * np.sin(np.pi * t / tau) ** 2 * np.cos(omega * (t - 0.5 * tau) + float(cep)))
        out = medium.response(E0, omega, n_cycles=float(n_cycles), pts_per_cycle=int(pts_per_cycle), field_fn=field,
                              **response_kw)
        kind = signal
        if kind == "auto":
            kind = next((k for k in ("acceleration", "current", "dipole") if out.get(k) is not None), "")
            if not kind:
                raise ValueError("the medium's response has no acceleration, current or dipole record")
        axis, vals = merged_spectrum(np.asarray(out["t"], float), np.real(np.asarray(out[kind])), omega,
                                     t_center=0.5 * tau, kind=kind)
        extras = {k: float(out[k]) for k in ("ionization_fraction", "ground_state_depletion")
                  if out.get(k) is not None and np.ndim(out[k]) == 0}
        return axis, vals, extras
    params = {k: getattr(medium, k) for k in ("a", "Z", "dx", "dt")
              if isinstance(getattr(medium, k, None), (int, float))}
    Ip = getattr(medium, "Ip", None)
    meta = {"medium": name or getattr(medium, "name", type(medium).__name__),
            "model": f"{type(medium).__module__}.{type(medium).__name__}", "n_cycles": float(n_cycles),
            "pts_per_cycle": int(pts_per_cycle), "envelope": "sin2", "signal": signal, "window": "hann over the record",
            "Ip": float(Ip) if isinstance(Ip, (int, float)) else None, "medium_parameters": _jsonable(params)}
    return _Response(fn, meta)


def tdse1d_response(atom: Any = None, *, n_cycles: float = 8.0, pts_per_cycle: int = 200,
                    **atom_kw: Any) -> Callable[..., Any]:
    """:func:`medium_response` of a :class:`media.tdse1d.TDSEAtom1D` (built from ``atom_kw`` when ``atom`` is None) with
    its dipole acceleration <-dV/dx> - E(t) (the record of its split-operator propagation)."""
    if atom is None:
        from .tdse1d import TDSEAtom1D
        atom = TDSEAtom1D(**atom_kw)
    return medium_response(atom, n_cycles=n_cycles, pts_per_cycle=pts_per_cycle, signal="acceleration", name="tdse1d")
