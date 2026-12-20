# SPDX-License-Identifier: MIT
"""QuTiP bridge: converters, displaced-frame truncation, correlation engine.

A bidirectional bridge between ultrafastQ's native NumPy state
representations (photon-number distributions, :class:`GaussianState`,
:class:`CoherentSuperposition`) and ``qutip.Qobj``, plus the
displaced-frame machinery that makes Fock-space methods tractable for
bright drivers (amplitudes α ~ 10⁶ never need Fock support — only the
deviations from the coherent mean do).

Conventions (enforced library-wide):
* Tensor ordering: matter first, field modes ascending —
  ``dims = [[matter], [field_1], [field_2], ...]``.
* Quadratures: ``x = (a + a†)/√2`` (vacuum Var = 1/2), matching
  :mod:`ultrafastq.states`.

QuTiP is an *optional* dependency: everything in the core library keeps
working without it; importing this module without qutip raises a clear
error at call time, not at import time.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from ..qed.conditioning import CoherentSuperposition
from ..states.core import GaussianState

try:  # optional dependency
    import qutip as qt

    HAS_QUTIP = True
except ImportError:  # pragma: no cover
    qt = None
    HAS_QUTIP = False


def _require_qutip():
    if not HAS_QUTIP:
        raise ImportError(
            "this feature requires qutip; install with pip install "
            "'ultrafastq[qutip]' or pip install qutip"
        )


# ---------------------------------------------------------------------------
# Converters: ultrafastQ ↔ QuTiP
# ---------------------------------------------------------------------------

def pn_to_qobj(pn: np.ndarray) -> "qt.Qobj":
    """Photon-number distribution → diagonal (phase-averaged) density matrix.

    A ``P(n)`` array carries no phase information, so the faithful Qobj is
    the Fock-diagonal mixed state ``ρ = Σ P(n) |n⟩⟨n|``.
    """
    _require_qutip()
    pn = np.asarray(pn, dtype=float)
    return qt.Qobj(np.diag(pn / pn.sum()))


def qobj_to_pn(state: "qt.Qobj") -> np.ndarray:
    """Qobj (ket or density matrix) → photon-number distribution."""
    _require_qutip()
    rho = state.proj() if state.isket else state
    return np.real(np.diag(rho.full()))


def gaussian_to_qobj(state: GaussianState, n_max: int = 60) -> "qt.Qobj":
    """GaussianState → Fock-space density matrix (displaced squeezed thermal).

    Decomposes the covariance matrix into a rotation, squeezing, and
    symmetric thermal part, then builds
    ``ρ = D(α) R(φ) S(r) ρ_th S†(r) R†(φ) D†(α)`` with QuTiP operators.

    Parameters
    ----------
    state : GaussianState
        Native Gaussian state (vacuum Var = 1/2 convention).
    n_max : int
        Fock cutoff; auto-escalation warning if the top state is populated
        above 1e−6 (the library's truncation policy).
    """
    _require_qutip()
    # symplectic eigenvalue: cov = S_symp (nu * I/2 ... ) — for single mode
    nu = 2.0 * np.sqrt(np.linalg.det(state.cov))  # = 2n_th + 1
    n_th = max((nu - 1.0) / 2.0, 0.0)
    # squeezing and angle from the covariance eigen-decomposition
    evals, evecs = np.linalg.eigh(state.cov)
    r = 0.25 * np.log(evals[1] / evals[0])
    phi = np.arctan2(evecs[1, 0], evecs[0, 0])
    alpha = (state.mean[0] + 1j * state.mean[1]) / np.sqrt(2.0)

    rho = qt.thermal_dm(n_max, n_th)
    S = qt.squeeze(n_max, r * np.exp(2j * phi))
    D = qt.displace(n_max, alpha)
    out = D * S * rho * S.dag() * D.dag()
    check_truncation(out)
    return out


def qobj_to_gaussian(state: "qt.Qobj") -> GaussianState:
    """Qobj → GaussianState by moment matching (mean vector + covariance).

    Faithful only for Gaussian states; for non-Gaussian states this returns
    the Gaussian with matching first and second moments.
    """
    _require_qutip()
    n = state.dims[0][0] if state.isket else state.dims[0][0]
    a = qt.destroy(n)
    x = (a + a.dag()) / np.sqrt(2.0)
    p = (a - a.dag()) / (1j * np.sqrt(2.0))
    rho = state.proj() if state.isket else state
    mx = qt.expect(x, rho)
    mp = qt.expect(p, rho)
    vxx = qt.expect(x * x, rho) - mx**2
    vpp = qt.expect(p * p, rho) - mp**2
    vxp = 0.5 * qt.expect(x * p + p * x, rho) - mx * mp
    return GaussianState(
        mean=np.array([np.real(mx), np.real(mp)]),
        cov=np.array([[np.real(vxx), np.real(vxp)],
                      [np.real(vxp), np.real(vpp)]]),
    )


def superposition_to_qobj(
    state: CoherentSuperposition, n_max: int = 80
) -> "qt.Qobj":
    """CoherentSuperposition → normalized Fock-space ket ``Σ cᵢ |αᵢ⟩``."""
    _require_qutip()
    ket = sum(
        complex(c) * qt.coherent(n_max, complex(a))
        for c, a in zip(state.coeffs, state.amplitudes)
    )
    ket = ket.unit()
    check_truncation(ket)
    return ket


def check_truncation(state: "qt.Qobj", tol: float = 1e-6) -> float:
    """The truncation policy: warn when the top Fock state is populated.

    Returns the top-state population; warns above ``tol`` so callers can
    auto-escalate ``n_max``.
    """
    _require_qutip()
    rho = state.proj() if state.isket else state
    top = float(np.real(rho.full()[-1, -1]))
    if top > tol:
        warnings.warn(
            f"Fock truncation suspect: top-state population {top:.2e} > "
            f"{tol:.0e}; increase n_max", stacklevel=2
        )
    return top


# ---------------------------------------------------------------------------
# Displaced frame: the bright-driver enabling technique
# ---------------------------------------------------------------------------

class displaced_frame:
    """Context manager for Fock-space work in the frame displaced by α.

    Physical driver amplitudes (α ~ 10⁶) can never be Fock-truncated
    directly; the community technique is to shift the coherent mean away
    with ``D†(α)`` and truncate only the *deviations*.  Inside the context,
    states are in the displaced frame; ``to_lab(state)`` maps back.

    Example
    -------
    >>> with displaced_frame(alpha=1e6, n_max=40) as fr:
    ...     dev = qt.squeeze(fr.n_max, 0.3) * qt.basis(fr.n_max, 0)
    ...     lab_mean_n = fr.lab_mean_photon_number(dev)
    """

    def __init__(self, alpha: complex, n_max: int = 40):
        _require_qutip()
        self.alpha = complex(alpha)
        self.n_max = int(n_max)

    def __enter__(self) -> "displaced_frame":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def lab_mean_photon_number(self, dev_state: "qt.Qobj") -> float:
        """⟨n⟩ in the lab frame: |α|² + 2 Re[α*⟨a⟩_dev] + ⟨n⟩_dev."""
        a = qt.destroy(self.n_max)
        rho = dev_state.proj() if dev_state.isket else dev_state
        a_mean = complex(qt.expect(a, rho))
        n_dev = float(np.real(qt.expect(a.dag() * a, rho)))
        return float(
            abs(self.alpha) ** 2
            + 2.0 * np.real(np.conj(self.alpha) * a_mean)
            + n_dev
        )

    def lab_quadrature_variance(
        self, dev_state: "qt.Qobj", theta: float = 0.0
    ) -> float:
        """Quadrature variance is displacement-invariant: computed in-frame."""
        a = qt.destroy(self.n_max)
        xq = (a * np.exp(-1j * theta) + a.dag() * np.exp(1j * theta)) / np.sqrt(2)
        rho = dev_state.proj() if dev_state.isket else dev_state
        return float(
            np.real(qt.expect(xq * xq, rho)) - np.real(qt.expect(xq, rho)) ** 2
        )


# ---------------------------------------------------------------------------
# Correlation-function engine (works on Qobj and native states)
# ---------------------------------------------------------------------------

def g1_qobj(state: "qt.Qobj") -> float:
    """Normalized first-order coherence ``|⟨a⟩|²/⟨n⟩`` of a single mode.

    1 for coherent states; 0 for any phase-symmetric state (Fock, thermal,
    squeezed vacuum) — the operational content of the HHG coherence
    controversy: harmonics can carry ⟨a⟩ = 0 yet perfect g⁽²⁾ structure.
    """
    _require_qutip()
    n = state.dims[0][0]
    a = qt.destroy(n)
    rho = state.proj() if state.isket else state
    nbar = float(np.real(qt.expect(a.dag() * a, rho)))
    if nbar == 0:
        return float("nan")
    return float(abs(complex(qt.expect(a, rho))) ** 2 / nbar)


def g2_qobj(state: "qt.Qobj") -> float:
    """``g⁽²⁾(0) = ⟨a†a†aa⟩ / ⟨a†a⟩²`` for a single-mode Qobj."""
    _require_qutip()
    n = state.dims[0][0]
    a = qt.destroy(n)
    rho = state.proj() if state.isket else state
    nbar = float(np.real(qt.expect(a.dag() * a, rho)))
    if nbar == 0:
        return float("nan")
    num = float(np.real(qt.expect(a.dag() * a.dag() * a * a, rho)))
    return num / nbar**2


def mandel_q_qobj(state: "qt.Qobj") -> float:
    """Mandel Q from a Qobj; Q < 0 witnesses non-classicality."""
    _require_qutip()
    n = state.dims[0][0]
    num = qt.num(n)
    rho = state.proj() if state.isket else state
    nbar = float(np.real(qt.expect(num, rho)))
    if nbar == 0:
        return float("nan")
    var = float(np.real(qt.expect(num * num, rho))) - nbar**2
    return (var - nbar) / nbar


def squeezing_db_qobj(state: "qt.Qobj", n_theta: Optional[int] = None) -> float:
    """Minimum quadrature variance over LO phase, in dB relative to vacuum.

    ``−10 log₁₀(2 min_θ Var X_θ)`` with the vacuum at Var = 1/2 —
    positive values mean squeezing below vacuum. The minimum is exact: with
    ``X_θ = (a e^{−iθ} + a† e^{iθ})/√2`` and ``α = ⟨a⟩``,
    ``Var X_θ = ⟨a a† + a† a⟩/2 − |α|² + Re[e^{−2iθ}(⟨a²⟩ − α²)]``, whose
    minimum over θ is ``⟨a a† + a† a⟩/2 − |α|² − |⟨a²⟩ − α²|`` (the operators
    of the truncated space, as the state's). ``n_theta`` samples the phase on
    that many angles of [0, π) instead, the minimum of that grid.
    """
    _require_qutip()
    n = state.dims[0][0]
    a = qt.destroy(n)
    rho = state.proj() if state.isket else state
    if n_theta is None:
        alpha = complex(qt.expect(a, rho))
        sym = float(np.real(qt.expect(a * a.dag() + a.dag() * a, rho))) / 2.0
        pair = complex(qt.expect(a * a, rho)) - alpha ** 2
        best = sym - abs(alpha) ** 2 - abs(pair)
        return float(-10.0 * np.log10(2.0 * best))
    best = np.inf
    for th in np.linspace(0, np.pi, int(n_theta), endpoint=False):
        xq = (a * np.exp(-1j * th) + a.dag() * np.exp(1j * th)) / np.sqrt(2)
        v = float(np.real(qt.expect(xq * xq, rho))
                  - np.real(qt.expect(xq, rho)) ** 2)
        best = min(best, v)
    return float(-10.0 * np.log10(2.0 * best))
