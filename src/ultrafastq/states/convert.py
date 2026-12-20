# SPDX-License-Identifier: MIT
"""The conversion lattice between representations: edges with explicit refusals.

A conversion that cannot meet its tolerance raises with the diagnostic that
justified the refusal; nothing is silently approximated.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from ..capability import Budget, BudgetExceeded, UnsupportedCapability

CONVERSIONS: Dict[Tuple[str, str], Callable] = {}
REPRESENTATIONS: Dict[str, Callable[[Any], bool]] = {}      # name -> predicate, registered by plugins


def register_representation(name: str, predicate: Callable[[Any], bool], *, replace: bool = False) -> None:
    """Let the lattice recognize a representation added from outside the library (extension archetype A3)."""
    if name in REPRESENTATIONS and not replace:
        raise ValueError(f"representation {name!r} already registered")
    REPRESENTATIONS[name] = predicate


def representation_of(state: Any) -> str:
    for name, pred in REPRESENTATIONS.items():
        try:
            if pred(state):
                return name
        except Exception:
            continue
    name = type(state).__name__
    if name in ("MultimodeGaussianState", "GaussianState"):
        return "G"
    if name in ("SumOfGaussians", "PolyGaussianState", "MultimodeLCoG"):
        return "L"
    if name == "HybridState":
        return "H"
    if name == "Ensemble":
        return "E"
    if name == "EdgeworthState":
        return "L"
    if name == "Cumulants":
        return "K"
    if hasattr(state, "full") and hasattr(state, "dims"):      # a QuTiP Qobj
        return "F"
    raise UnsupportedCapability(f"no representation known for {name}")


def register_conversion(source: str, target: str, fn: Callable, *, replace: bool = False) -> None:
    if (source, target) in CONVERSIONS and not replace:
        raise ValueError(f"conversion {source}->{target} already registered")
    CONVERSIONS[(source, target)] = fn


def convert(state: Any, rep: str, budget: Budget | None = None, **kw: Any) -> Any:
    src = representation_of(state)
    if src == rep:
        return state
    fn = CONVERSIONS.get((src, rep))
    if fn is None:
        raise UnsupportedCapability(f"no conversion {src}->{rep}; registered: {sorted(CONVERSIONS)}")
    return fn(state, budget or Budget(), **kw)


# --- the edges the existing cores support ------------------------------------------------------------------

_GAUSSIAN_CLASSES = ("states.GaussianState (one mode, quadratures), gaussian_multimode.MultimodeGaussianState "
                     "(interleaved quadratures) and phasespace.GaussianState (complex amplitudes mu, N, Mm)")


def _quadrature_gaussian(state: Any, edge: str) -> Any:
    """A Gaussian ("G") state in the library's quadrature form, for the single-mode G edges.

    ``states.GaussianState`` and ``gaussian_multimode.MultimodeGaussianState`` pass unchanged (the edge refuses a
    multimode one). A one-mode ``phasespace.GaussianState`` (complex amplitudes: ``mu = <a>``, ``N = <da^dag da>``, ``Mm
    = <da da>``) becomes the ``states.GaussianState`` of the same moments, ``mean = sqrt2 (Re mu, Im mu)`` and ``cov =
    [[1/2 + N + Re Mm, Im Mm], [Im Mm, 1/2 + N - Re Mm]]`` (``a = (x + i p)/sqrt2``, vacuum 1/2: the inverse of
    ``phasespace.from_quadratures``; nothing is added to the covariance); a multimode one is refused like a multimode
    ``MultimodeGaussianState``. Anything else recognized as "G" raises a ``TypeError`` naming the supported classes."""
    import numpy as np

    from .core import GaussianState
    if isinstance(state, GaussianState) or hasattr(state, "reduced_single"):     # states / gaussian_multimode
        return state
    if all(hasattr(state, name) for name in ("mu", "N", "Mm")):                 # phasespace.GaussianState
        mu = np.atleast_1d(np.asarray(state.mu, complex))
        if mu.size != 1:
            raise UnsupportedCapability(f"{edge} is registered for single-mode states, not {mu.size} modes")
        a = complex(mu[0])
        n = float(np.real(np.asarray(state.N).reshape(-1)[0]))
        m = complex(np.asarray(state.Mm).reshape(-1)[0])
        return GaussianState(mean=np.sqrt(2.0) * np.array([a.real, a.imag]),
                             cov=np.array([[0.5 + n + m.real, m.imag], [m.imag, 0.5 + n - m.real]]))
    raise TypeError(f"{type(state).__module__}.{type(state).__name__} is taken for a Gaussian state, but the G "
                    f"conversions support {_GAUSSIAN_CLASSES}")


def _g_to_l(state: Any, budget: Budget, **kw: Any) -> Any:
    from ..nongaussian import SumOfGaussians
    from .core import GaussianState
    state = _quadrature_gaussian(state, "G->L")
    st = state if isinstance(state, GaussianState) else (state.reduced_single(0) if state.n_modes == 1 else None)
    if st is None:
        raise UnsupportedCapability("G->L is registered for single-mode states; the multimode LCoG construction is not "
                                    "implemented")
    return SumOfGaussians.from_gaussian(st.mean, st.cov)


def _g_to_f(state: Any, budget: Budget, **kw: Any) -> Any:
    """G -> F: the QuTiP density matrix of a single-mode Gaussian state on ``n_max`` Fock levels.

    The truncation is judged by the weight the cut leaves out: the state is refused when the population of the top
    level, or the relative deficit of its mean photon number against the Gaussian closed form, ``|<n>_F - <n>_G| /
    max(1, <n>_G)``, exceeds ``tolerance`` (default 1e-6). A truncation beyond the library's policy (1e-6, or the
    tolerance when it is stricter) warns once ("Fock truncation suspect"), whether the state is then refused or accepted
    under a looser tolerance.
    """
    import warnings

    import numpy as np

    from ..qutip_bridge import gaussian_to_qobj
    from .core import GaussianState
    state = _quadrature_gaussian(state, "G->F")
    if isinstance(state, GaussianState):
        st = state
    elif state.n_modes == 1:
        st = state.reduced_single(0)
    else:
        raise UnsupportedCapability(f"G->F is registered for single-mode states, not {state.n_modes} modes; reduce the "
                                    "state to one mode first (reduced_single)")
    n_max = int(kw.get("n_max", budget.fock_dimension or 40))
    if budget.fock_dimension is not None and n_max > budget.fock_dimension:
        raise BudgetExceeded(f"Fock dimension {n_max} exceeds budget {budget.fock_dimension}")
    tol = float(kw.get("tolerance", 1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the bridge warns on the top level alone; judged once below
        q = gaussian_to_qobj(st, n_max)
    pops = np.real(np.diag(q.full()))
    top = float(pops[-1])
    n_fock = float(np.arange(pops.size) @ pops)
    n_gauss = float(st.mean_photon_number)
    deficit = abs(n_fock - n_gauss) / max(1.0, n_gauss)
    worst = max(top, deficit)
    if worst > min(tol, 1e-6):
        warnings.warn(f"Fock truncation suspect: at n_max={n_max} the top-state population is {top:.2e} and the mean "
                      f"photon number {n_fock:.6g} against {n_gauss:.6g} of the Gaussian state", stacklevel=3)
    if worst > tol:
        raise BudgetExceeded(f"Fock truncation at n_max={n_max} leaves a top-level population {top:.2e} and a mean photon "
                             f"number {n_fock:.6g} against {n_gauss:.6g} (relative deficit {deficit:.2e}); raise n_max or "
                             "the budget")
    return q


def _h_to_g(state: Any, budget: Budget, **kw: Any) -> Any:
    """Trace the matter and hand back a Gaussian field only when the Gaussianity deficit allows (refuses otherwise)."""
    from ..hybrid.operations import reduce_field
    return reduce_field(state, rep="G", tol=kw.get("tol", 1e-8))


def _fock_wigner(rho: Any, x: Any, p: Any, indexing: str = "ij") -> Any:
    """Wigner function W(x, p) (rows x, columns p with ``indexing="ij"``, the default; rows p, columns x with
    ``"xy"``) of a density matrix ``rho`` in the Fock basis, in the library's
    quadratures (``a = (x + i p)/sqrt2``, vacuum W(0, 0) = 1/pi, ``∫ W dx dp = 1``), from the closed form of the Wigner
    function of ``|n + l><n|``,

        W = ((-1)^n / pi) sqrt(n! / (n + l)!) (sqrt2 (x - i p))^l e^{-(x^2 + p^2)} L_n^(l)(2 (x^2 + p^2)),

    whose real normalized radial parts g_n^(l) = (-1)^n sqrt(n!/(n+l)!) (sqrt2 r)^l e^{-r^2} L_n^(l)(2 r^2) follow the
    three-term recurrence g_{n+1} = -[(2n + 1 + l - 2r^2) g_n + sqrt(n (n + l)) g_{n-1}] / sqrt((n + 1)(n + l + 1)) from
    g_0 = (sqrt2 r)^l e^{-r^2} / sqrt(l!)."""
    import numpy as np
    from scipy.special import gammaln

    rho = np.asarray(rho, complex)
    d = rho.shape[0]
    X, P = np.meshgrid(np.asarray(x, float), np.asarray(p, float), indexing=indexing)
    r2 = X * X + P * P
    log_s = 0.5 * np.log(np.where(r2 > 0.0, 2.0 * r2, 1.0))         # log(sqrt2 r)
    turn = np.exp(-1j * np.arctan2(P, X))                            # (x - i p) / r
    W = np.zeros_like(r2)
    phase = np.ones_like(turn)
    for l in range(d):
        if l:
            phase = phase * turn
        g_prev = np.zeros_like(r2)
        g = np.exp(l * log_s - r2 - 0.5 * gammaln(l + 1)) if l else np.exp(-r2)
        if l:
            g = np.where(r2 > 0.0, g, 0.0)
        for n in range(d - l):
            c = rho[n + l, n]
            if c != 0:
                W += np.real(c) * g if l == 0 else 2.0 * np.real(c * phase) * g
            g, g_prev = -((2 * n + 1 + l - 2.0 * r2) * g + np.sqrt(n * (n + l)) * g_prev) / np.sqrt((n + 1.0) * (n + l + 1.0)), g
    return W / np.pi


#: The relative Hilbert-Schmidt distance between the field and its Edgeworth state above which the H -> L edge warns.
EDGEWORTH_WARN = 0.05


def _edgeworth_discard(state: Any, ed: Any) -> dict:
    """What the Edgeworth state of a hybrid field leaves out: the relative Hilbert-Schmidt distance
    ``eps = (∫ (W - W_E)^2 / ∫ W^2)^(1/2) = ||rho - rho_E||_HS / ||rho||_HS`` (Tr(A B) = 2 pi ∫ W_A W_B) between the
    reduced field's Wigner function W and the Edgeworth state's W_E, and the two minima, on a grid around the frame's
    centre that covers the Fock cutoff (half-width sqrt(2 d + 1) + 4, spacing below pi / (2 sqrt(2 (2 d + 1))), so
    that the trapezoid sums resolve W^2)."""
    import numpy as np

    rho = state.reduced_field_dm()
    d = rho.shape[0]
    al = complex(getattr(state.field, "displacement", None) or 0.0)
    centre = np.sqrt(2.0) * np.array([al.real, al.imag])
    half = np.sqrt(2.0 * d + 1.0) + 4.0
    h = min(0.25, np.pi / (2.0 * np.sqrt(2.0 * (2.0 * d + 1.0))))
    u = h * np.arange(-int(np.ceil(half / h)), int(np.ceil(half / h)) + 1)    # the frame's centre is a grid point
    W = _fock_wigner(rho, u, u)                                       # the frame's field, centred at the origin
    W_E = ed.wigner(u + centre[0], u + centre[1])                     # the Edgeworth state in the lab frame
    eps = float(np.sqrt(np.sum((W - W_E) ** 2) / max(np.sum(W ** 2), 1e-300)))
    return {"relative_hs_distance": eps, "wigner_min": float(W.min()), "edgeworth_wigner_min": float(W_E.min())}


def _h_to_l(state: Any, budget: Budget, **kw: Any) -> Any:
    """Trace the matter and build the Edgeworth (third-cumulant) field state, saying what it leaves out.

    The Edgeworth state keeps the first three quadrature cumulants of the field
    (:meth:`~ultrafastq.nongaussian.EdgeworthState.from_hybrid`) and drops the rest: a phase-symmetric field (a Fock
    state, an even cat, the field of a Jaynes-Cummings swap) has no third cumulant, and its Edgeworth state is the
    Gaussian of its covariance. The edge measures the loss, the relative Hilbert-Schmidt distance ``eps`` between the
    field and the Edgeworth state (:func:`_edgeworth_discard`; stored with the Wigner minima in the result's ``meta``),
    and warns when it exceeds :data:`EDGEWORTH_WARN` (0.05), naming the exact route (``reduce_field(state)``, the
    density matrix); with ``tolerance=`` it refuses above that distance instead (``UnsupportedCapability``). The
    third-cumulant regime the rung is built for stays well below the warning: the weakly driven two-level emitter
    (``TwoLevelEmitterSource``) gives eps = 0.0006 at g = 0.01 and 0.010 at g = 0.02."""
    import warnings

    from ..nongaussian.edgeworth import EdgeworthState
    ed = EdgeworthState.from_hybrid(state)
    loss = _edgeworth_discard(state, ed)
    ed.meta.update(loss)
    eps, tol = loss["relative_hs_distance"], kw.get("tolerance")
    why = (f"H->L keeps the first three cumulants of the field: its Edgeworth state differs from the field by a "
           f"relative Hilbert-Schmidt distance {eps:.3f} (Wigner minimum {loss['edgeworth_wigner_min']:+.3f} against "
           f"{loss['wigner_min']:+.3f} of the field); the exact field is reduce_field(state) (its density matrix, F)")
    if tol is not None:
        if eps > float(tol):
            raise UnsupportedCapability(f"{why}, above the tolerance {float(tol):g}")
    elif eps > EDGEWORTH_WARN:
        warnings.warn(why, stacklevel=3)
    return ed


def _k_to_g(state: Any, budget: Budget, **kw: Any) -> Any:
    return state.to_state("G")


def _k_to_l(state: Any, budget: Budget, **kw: Any) -> Any:
    from ..nongaussian.edgeworth import EdgeworthState
    return EdgeworthState.from_cumulants(state, **kw)


register_conversion("G", "L", _g_to_l)
register_conversion("G", "F", _g_to_f)
register_conversion("H", "G", _h_to_g)
register_conversion("H", "L", _h_to_l)
register_conversion("K", "G", _k_to_g)
register_conversion("K", "L", _k_to_l)

__all__ = ["CONVERSIONS", "REPRESENTATIONS", "representation_of", "register_representation", "register_conversion", "convert"]
