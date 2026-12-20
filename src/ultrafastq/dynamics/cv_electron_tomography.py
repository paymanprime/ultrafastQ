# SPDX-License-Identifier: MIT
"""Continuous-variable tomography of free electrons and the stability of its inverse problem (Fang, Kuttruff, Zhao,
Moehrle, Hommelhoff & Baum, 'Quantum tomography of free electrons', arXiv:2606.25397 (2026); Oberender,
'Well-posedness and instability of free electron quantum tomography', arXiv:2603.15058 (2026)).

Tomography of a free electron normally needs discrete energy sidebands.  The first reference removes that
restriction: two monochromatic laser waves shifted in frequency by Δ split the electron into two interfering paths
whose energies differ by δ = ħΔ, so the recorded spectrum at relative phase φ is

    I(E; δ, φ) = |a|²ρ(E, E) + |b|²ρ(E−δ, E−δ) + 2|ab| Re[e^{iφ}ρ(E, E−δ)],

and the off-diagonal of the density matrix at shear δ follows in closed form from four phases,

    ρ(E, E−δ) = [(I₀ − I_π) + i(I_{3π/2} − I_{π/2})] / (4|ab|),

which is the explicit inversion map the preprint leaves implicit.  Scanning δ fills the density matrix diagonal by
diagonal, Hermiticity fixes the other half, and a projection onto the positive semi-definite cone returns a physical
state.

That projection is not cosmetic.  The second reference studies the same reconstruction as a constrained linear
inverse problem — recover a positive semi-definite trace-one operator from its diagonal in several bases — and shows
that the constraint makes the problem well-posed while no *global* stability estimate exists: the forward map's
smallest singular values approach zero as the truncation grows, so an unconstrained estimator amplifies noise without
bound and any estimator converges arbitrarily slowly.  The functions here measure both statements: the singular
spectrum and its condition number, and the reconstruction error with and without the constraint."""

from __future__ import annotations

import numpy as np

PHASES = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)


def sheared_spectrum(rho: np.ndarray, shear: int, phase: float, *, amplitudes: tuple = (1.0, 1.0)) -> np.ndarray:
    """The measured energy spectrum for one shear and one relative phase (energies indexed on the ladder)."""
    r = np.asarray(rho, complex)
    n = r.shape[0]
    a, b = float(amplitudes[0]), float(amplitudes[1])
    diag = np.real(np.diag(r))
    shifted = np.zeros(n)
    off = np.zeros(n, complex)
    for i in range(n):
        j = i - int(shear)
        if 0 <= j < n:
            shifted[i] = diag[j]
            off[i] = r[i, j]
    return a**2 * diag + b**2 * shifted + 2 * a * b * np.real(np.exp(1j * float(phase)) * off)


def measure(rho: np.ndarray, shears=None, *, amplitudes: tuple = (1.0, 1.0), shots: int | None = None,
            seed: int = 0) -> dict:
    """The full interference data set: spectra at four phases for each shear, optionally with shot noise."""
    r = np.asarray(rho, complex)
    n = r.shape[0]
    shears = range(0, n) if shears is None else shears
    rng = np.random.default_rng(int(seed))
    data = {}
    for s in shears:
        rows = []
        for ph in PHASES:
            spec = sheared_spectrum(r, s, ph, amplitudes=amplitudes)
            if shots:
                p = np.clip(spec, 0, None)
                total = p.sum()
                counts = rng.multinomial(int(shots), p / total) if total > 0 else np.zeros(n)
                spec = counts / int(shots) * total
            rows.append(spec)
        data[int(s)] = np.array(rows)
    return {"data": data, "amplitudes": amplitudes, "dim": n}


def invert_shearing(measurement: dict) -> np.ndarray:
    """The explicit inversion: four phases give the complex off-diagonal at each shear, Hermiticity fills the rest."""
    n = int(measurement["dim"])
    a, b = measurement["amplitudes"]
    rho = np.zeros((n, n), complex)
    for s, rows in measurement["data"].items():
        i0, i90, i180, i270 = rows
        off = ((i0 - i180) + 1j * (i270 - i90)) / (4 * float(a) * float(b))
        for i in range(n):
            j = i - int(s)
            if 0 <= j < n:
                rho[i, j] = off[i]
                rho[j, i] = np.conj(off[i])
    return rho


def _simplex_projection(w: np.ndarray, total: float) -> np.ndarray:
    """Euclidean projection of a real vector onto the simplex {x >= 0, sum x = total}."""
    u = np.sort(w)[::-1]
    css = np.cumsum(u) - float(total)
    ind = np.arange(1, w.size + 1)
    k = ind[u - css / ind > 0][-1]
    return np.maximum(w - css[k - 1] / k, 0.0)


def psd_projection(rho: np.ndarray, *, trace: float = 1.0) -> np.ndarray:
    """Nearest positive semi-definite matrix of the given trace (Frobenius norm) — the constraint that makes the problem
    well-posed: the Hermitian part's eigenvalues are projected onto the simplex of that sum, its eigenvectors kept."""
    t = float(trace)
    if not t > 0:
        raise ValueError(f"trace must be > 0, got {t}")
    r = 0.5 * (np.asarray(rho, complex) + np.asarray(rho, complex).conj().T)
    w, v = np.linalg.eigh(r)
    return (v * _simplex_projection(np.real(w), t)) @ v.conj().T


def reconstruct(measurement: dict, *, constrain: bool = True) -> dict:
    """Invert and, if asked, project onto physical states."""
    raw = invert_shearing(measurement)
    rho = psd_projection(raw) if constrain else raw
    w = np.linalg.eigvalsh(0.5 * (raw + raw.conj().T))
    return {"rho": rho, "raw": raw, "min_eigenvalue_raw": float(np.min(np.real(w))),
            "trace_raw": float(np.real(np.trace(raw)))}


def fidelity(rho: np.ndarray, sigma: np.ndarray, *, squared: bool = False) -> float:
    """Fidelity between two density matrices, in one of its two conventions.

    The default is the root fidelity Tr√(√ρ σ √ρ), which for a pure ρ = |ψ⟩⟨ψ| is √⟨ψ|σ|ψ⟩.  ``squared=True`` returns
    its square, the Uhlmann–Jozsa fidelity (Tr√(√ρ σ √ρ))², which for a pure ρ is the overlap ⟨ψ|σ|ψ⟩: the convention
    of :func:`ultrafastq.dynamics.electron_tomography.state_fidelity`, of the tutorials and of the papers."""
    from scipy.linalg import sqrtm
    root = sqrtm(np.asarray(rho, complex))
    f = float(np.real(np.trace(sqrtm(root @ np.asarray(sigma, complex) @ root))))
    return f * f if squared else f


def coherence_profile(rho: np.ndarray) -> np.ndarray:
    """Mean modulus of the off-diagonals at each shear — the coherence the interference measures."""
    r = np.asarray(rho, complex)
    n = r.shape[0]
    return np.array([float(np.mean([abs(r[i, i - s]) for i in range(s, n)])) if s < n else 0.0 for s in range(n)])


def forward_operator(dim: int, shears=None, *, amplitudes: tuple = (1.0, 1.0)) -> np.ndarray:
    """Matrix of the linear map from the real parameters of a Hermitian ρ to the recorded spectra, used for the
    singular-value analysis of the inverse problem."""
    n = int(dim)
    shears = range(0, n) if shears is None else list(shears)
    cols = []
    for b in _hermitian_basis(n):
        rows = [sheared_spectrum(b, s, ph, amplitudes=amplitudes) for s in shears for ph in PHASES]
        cols.append(np.concatenate(rows))
    return np.array(cols).T


def stability_report(dim: int, shears=None, **kw) -> dict:
    """Singular spectrum of the forward map: the condition number and the smallest singular value, whose decay is the
    instability the second reference proves."""
    a = forward_operator(dim, shears, **kw)
    s = np.linalg.svd(a, compute_uv=False)
    s = s[s > 0]
    return {"singular_values": s, "largest": float(s[0]), "smallest": float(s[-1]),
            "condition_number": float(s[0] / s[-1]), "rank": int(s.size), "parameters": int(dim**2)}


#: the probability a "whole" spectrogram may leave outside the energies it reads
_WHOLE_SPECTRUM_LEAK = 1e-14


def _pinem_matrix(coupling: complex, n: int, pad: int) -> np.ndarray:
    """The PINEM scattering matrix from the n levels of a state to the n + 2·pad energies read after the interaction:
    U_{mk} = J_{m−k}(2|g|) e^{i(m−k)φ} for the energies m = −pad..n−1+pad (rows) and the levels k = 0..n−1 (columns).
    It depends on m − k only, so a ladder of any length, odd or even, has one."""
    from scipy.special import jv
    g = complex(coupling)
    d = np.arange(-int(pad), int(n) + int(pad))[:, None] - np.arange(int(n))[None, :]
    return jv(d, 2.0 * abs(g)) * np.exp(1j * d * np.angle(g))


def _whole_spectrum_pad(couplings, leak: float = _WHOLE_SPECTRUM_LEAK) -> int:
    """The least number of energies beyond each end of a state's ladder that holds the whole output spectrum of every
    coupling: an electron on an end level leaves less than ``leak`` of its probability beyond them, Σ_{k>pad} J_k²(2|g|)
    for the largest |g|."""
    from scipy.special import jv
    g = max((abs(complex(c)) for c in couplings), default=0.0)
    k = np.arange(1, int(4.0 * g + 60.0) + 1)
    beyond = np.cumsum((jv(k, 2.0 * g) ** 2)[::-1])[::-1]                    # the probability at k and above
    below = np.nonzero(beyond < float(leak))[0]
    if not below.size:
        raise ValueError(f"no padding below {k[-1]} energies holds the spectrum to {leak:g}")
    return int(below[0])                                                     # beyond[i] sums the orders i + 1 and above


def _pad(couplings, pad) -> int:
    if isinstance(pad, str):
        if pad != "whole":
            raise ValueError(f"pad is a number of energies or 'whole', not {pad!r}")
        return _whole_spectrum_pad(couplings)
    if int(pad) != pad or int(pad) < 0:
        raise ValueError(f"pad must be a non-negative integer or 'whole', got {pad!r}")
    return int(pad)


def pinem_spectrograms(rho: np.ndarray, couplings, *, pad=0) -> np.ndarray:
    """The PINEM measurement of the second reference: the diagonal of the state in several bases, diag(U_g ρ U_g†),
    one row per coupling.

    The state ρ lives on d levels (d odd or even).  With ``pad=0`` each spectrogram is read on those d energies only:
    a window, which holds the output as long as the interaction moves little probability beyond the ends of the ladder
    (for an electron on the central level it holds J_0² + 2Σ_{k≤(d−1)/2} J_k²(2|g|): 0.998 at |g| = 0.6 and d = 5, 0.43
    at |g| = 2).  ``pad=p`` reads p more energies beyond each end (rows of d + 2p values), and ``pad="whole"`` as many
    as hold the whole output spectrum (an electron on an end level leaves less than 10⁻¹⁴ beyond them): the data a
    spectrometer records."""
    r = np.asarray(rho, complex)
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError(f"rho must be a square matrix, got shape {r.shape}")
    n = r.shape[0]
    couplings = list(couplings)
    p = _pad(couplings, pad)
    rows = []
    for g in couplings:
        u = _pinem_matrix(g, n, p)
        rows.append(np.real(np.einsum("ma,ab,mb->m", u, r, u.conj())))
    return np.array(rows)


def _hermitian_basis(n: int) -> list:
    """The basis of Hermitian n × n matrices of the parameter vectors: the n diagonal units, then for each pair i < j
    the real element E_ij + E_ji and the imaginary element i(E_ij − E_ji)."""
    basis = []
    for i in range(n):
        e = np.zeros((n, n), complex)
        e[i, i] = 1.0
        basis.append(e)
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros((n, n), complex)
            e[i, j] = e[j, i] = 1.0
            basis.append(e)
            e = np.zeros((n, n), complex)
            e[i, j] = 1j
            e[j, i] = -1j
            basis.append(e)
    return basis


def pinem_forward_operator(dim: int, couplings, *, pad=0) -> np.ndarray:
    """Matrix of ρ ↦ diag(U_g ρ U_g†) over a set of couplings, on the real parameters of a Hermitian ρ; ``pad`` as in
    :func:`pinem_spectrograms` (the energies read beyond each end of the ladder, or "whole")."""
    n = int(dim)
    couplings = list(couplings)
    p = _pad(couplings, pad)
    return np.array([pinem_spectrograms(b, couplings, pad=p).ravel() for b in _hermitian_basis(n)]).T


def pinem_stability(dim: int, couplings, *, pad=0) -> dict:
    """Singular spectrum of the PINEM map from the d² real parameters of a d-level state to its spectrograms (read on
    the d energies of the state with ``pad=0``, on the whole output spectrum with ``pad="whole"``; see
    :func:`pinem_spectrograms`).

    ``rank`` counts the singular values above the numerical tolerance, and the map is ``informationally_complete``
    when it reaches d².  ``condition_number`` is the ratio of the largest singular value to ``smallest_nonzero``, the
    smallest one above the tolerance.  For a complete map it is the condition number of the inversion, the factor by
    which an unconstrained estimator can amplify noise; its growth with d is the missing global stability of the second
    reference.  A map of lower rank has no inverse (its condition number is infinite): the ratio then describes only
    the parameters that the data fix, and ``null_dimension`` = d² − rank counts those they leave open."""
    couplings = list(couplings)
    a = pinem_forward_operator(dim, couplings, pad=pad)
    s = np.linalg.svd(a, compute_uv=False)
    tol = max(a.shape) * np.finfo(float).eps * s[0]
    rank = int(np.sum(s > tol))
    return {"singular_values": s, "largest": float(s[0]), "smallest_nonzero": float(s[rank - 1]),
            "condition_number": float(s[0] / s[rank - 1]), "rank": rank, "parameters": int(dim**2),
            "null_dimension": int(dim**2 - rank), "informationally_complete": bool(rank == dim**2),
            "energies_read": int(a.shape[0] // max(len(couplings), 1))}


def _hermitian_from_parameters(vec: np.ndarray, n: int) -> np.ndarray:
    """The Hermitian matrix of the parameter vector of `pinem_forward_operator` (diagonal, then Re and Im of the upper
    triangle, each off-diagonal basis element E_ij + E_ji or i(E_ij − E_ji))."""
    m = np.zeros((n, n), complex)
    m[np.arange(n), np.arange(n)] = vec[:n]
    iu, ju = np.triu_indices(n, 1)
    c = vec[n::2] + 1j * vec[n + 1::2]
    m[iu, ju] = c
    m[ju, iu] = np.conj(c)
    return m


def _parameters_from_hermitian(m: np.ndarray) -> np.ndarray:
    n = m.shape[0]
    iu, ju = np.triu_indices(n, 1)
    out = np.empty(n * n)
    out[:n] = np.real(np.diag(m))
    out[n::2] = np.real(m[iu, ju])
    out[n + 1::2] = np.imag(m[iu, ju])
    return out


def pinem_reconstruct(spectrograms: np.ndarray, dim: int, couplings, *, constrain: bool = True,
                      iterations: int = 5000, tol: float = 1e-12, full_output: bool = False):
    """Least-squares inversion of the PINEM data; with ``constrain`` the least-squares problem over density matrices
    (positive semi-definite, unit trace) — the constraint whose regularizing effect makes the problem well posed.

    The constrained problem is solved by accelerated projected gradient (FISTA with adaptive restart) in the Frobenius
    metric: the step is 1/L with L = ‖A‖², the Lipschitz constant of the gradient of ½‖A(ρ) − y‖² on an orthonormal
    basis of Hermitian matrices, and each step is followed by `psd_projection`, the Euclidean projection onto the
    density matrices.  It starts from the projected least-squares solution and stops when the projected-gradient step
    falls below ``tol`` (Frobenius norm), at most after ``iterations`` steps; a RuntimeWarning says when it did not
    converge.  The problem is convex, so the iteration converges to the constrained optimum (unique when the couplings
    are informationally complete).  ``full_output=True`` returns ``(rho, info)`` with the iterations used, the final
    step and whether it converged.

    The spectrograms hold one row per coupling, read on the ``dim`` energies of the state or on ``dim`` + 2p energies
    (the rows of ``pinem_spectrograms(..., pad=p)``); the length of the rows tells which.  With couplings that leave
    parameters of the state open (``pinem_stability``: ``null_dimension`` > 0) the least-squares solution is the one of
    least norm, and the constrained one is one of the density matrices that reproduce the data: the state itself when
    it is pure and no other density matrix shares its data, in general another one.
"""
    n = int(dim)
    couplings = list(couplings)
    y = np.asarray(spectrograms, float).ravel()
    width = y.size // max(len(couplings), 1)
    if not couplings or y.size != width * len(couplings) or width < n or (width - n) % 2:
        raise ValueError(f"the spectrograms hold {y.size} values for {len(couplings)} couplings: each row needs the "
                         f"{n} energies of the state or {n} + 2p")
    a = pinem_forward_operator(n, couplings, pad=(width - n) // 2)
    x, *_ = np.linalg.lstsq(a, y, rcond=None)
    rho_ls = _hermitian_from_parameters(x, n)
    if not constrain:
        return (rho_ls, {"iterations": 0, "step": 0.0, "converged": True}) if full_output else rho_ls
    # orthonormal coordinates: the off-diagonal basis elements have Frobenius norm sqrt(2)
    scale = np.ones(n * n)
    scale[n:] = np.sqrt(2.0)
    a_on = a / scale
    lip = float(np.linalg.norm(a_on, 2) ** 2)

    def project(z):
        return _parameters_from_hermitian(psd_projection(_hermitian_from_parameters(z / scale, n))) * scale

    z = project(x * scale)
    w, t = z.copy(), 1.0
    step, converged, k = float("inf"), False, 0
    for k in range(1, int(iterations) + 1):
        z_new = project(w - a_on.T @ (a_on @ w - y) / lip)
        step = float(np.linalg.norm(z_new - w))
        if step < float(tol):
            z, converged = z_new, True
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        if np.dot(w - z_new, z_new - z) > 0:                                 # adaptive restart of the momentum
            t_new, w = 1.0, z_new.copy()
        else:
            w = z_new + (t - 1.0) / t_new * (z_new - z)
        z, t = z_new, t_new
    if not converged:
        import warnings
        warnings.warn(f"pinem_reconstruct: projected gradient not converged after {int(iterations)} iterations "
                      f"(last step {step:.1e} > tol {float(tol):.0e}); raise iterations", RuntimeWarning, stacklevel=2)
    rho = _hermitian_from_parameters(z / scale, n)
    return (rho, {"iterations": int(k), "step": step, "converged": bool(converged)}) if full_output else rho


def noise_study(rho: np.ndarray, *, shots=(1000, 10000, 100000), n_trials: int = 8, seed: int = 0) -> dict:
    """Reconstruction error against counting noise, with and without the positivity constraint."""
    out = {"shots": [], "constrained": [], "unconstrained": []}
    for k, sh in enumerate(shots):
        c, u = [], []
        for t in range(int(n_trials)):
            m = measure(rho, shots=int(sh), seed=int(seed) + 100 * k + t)
            rec = reconstruct(m, constrain=True)
            raw = reconstruct(m, constrain=False)
            c.append(float(np.linalg.norm(rec["rho"] - rho)))
            u.append(float(np.linalg.norm(raw["rho"] - rho)))
        out["shots"].append(int(sh))
        out["constrained"].append(float(np.mean(c)))
        out["unconstrained"].append(float(np.mean(u)))
    return out


__all__ = ["PHASES", "coherence_profile", "fidelity", "forward_operator", "invert_shearing", "measure",
           "noise_study", "pinem_forward_operator", "pinem_reconstruct", "pinem_spectrograms", "pinem_stability",
           "psd_projection", "reconstruct", "sheared_spectrum", "stability_report"]
