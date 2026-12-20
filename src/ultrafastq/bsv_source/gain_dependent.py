# SPDX-License-Identifier: MIT
"""Gain-dependent Schmidt modes of a bright squeezed vacuum source.

At low gain the Schmidt modes of parametric down-conversion are the
singular vectors of the joint spectral amplitude ``F(ω_s, ω_i)`` and the
per-mode squeezing parameters scale with its singular values,
``r_k ∝ s_k = √λ_k`` with the Schmidt weights ``λ_k``, which is what
:func:`ultrafastq.bsv_source.schmidt_spectrum` returns (and labels
``fixed_shape_approximation``).  At high gain the mode *shapes* themselves
evolve along the crystal: the spectral and angular marginals broaden and
the effective mode number decreases, behaviour a gain-independent basis
cannot reproduce (Sharapova, Frascella, Riabinin, Pérez, Tikhonova,
Lemieux, Boyd, Leuchs, Chekhova, Phys. Rev. Research 2, 013371 (2020); Sharapova, Pérez, Tikhonova, Chekhova, Phys. Rev. A 91, 043816 (2015)).

This module integrates the coupled-mode equations in the frequency
representation and re-diagonalizes at every step.  With the signal and
idler operators collected in ``(a, b†)`` the Heisenberg equations of the
two-mode-squeezing generator are

    da/dz = Γ F(z) b† ,      db†/dz = Γ F(z)† a ,

so the transfer matrix ``T(z) = exp∫`` obeys ``dT/dz = Γ M(z) T`` with the
block generator ``M = [[0, F], [F†, 0]]``.  Writing
``a(z) = U(z) a(0) + V(z) b†(0)``, the singular values of ``V`` are
``sinh r_k(z)`` and its singular vectors are the instantaneous Schmidt
modes; ``U U† − V V† = 𝟙`` is the Bogoliubov identity, returned as a
consistency residual.  For a symmetric (degenerate) JSA the decomposition
reduces to the Takagi factorization up to mode phases.

The gain normalization matches :func:`high_gain_pdc`, so the two engines
can be compared directly: ``gain`` is the squeezing parameter of the
dominant Schmidt mode of the first-order solution, so a separable (rank-one) JSA produces a single
two-mode squeezer with parameter ``gain`` and a z-independent one
``r_k = gain √(λ_k/λ_0)``, the convention of :func:`schmidt_spectrum`, on
any frequency window.

The width of the spectral marginal is the half-width of its central 68.3 % interval (σ for a Gaussian marginal). A JSA
without phase matching (a pump ridge that fills the whole window) has a window-limited marginal under either measure.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.special import erf

from .high_gain import crystal_averaged_jsa, gain_coupling

_CORE_FRACTION = float(erf(1.0 / np.sqrt(2.0)))       # 68.27 %: the central interval of ±σ of a Gaussian


def _transfer_step(F: np.ndarray, gamma_dz: float) -> np.ndarray:
    """Exponential of the block generator over one step."""
    N = F.shape[0]
    M = np.zeros((2 * N, 2 * N), complex)
    M[:N, N:] = F
    M[N:, :N] = F.conj().T
    return expm(gamma_dz * M)


def _marginal_width_rms(weights: np.ndarray, modes: np.ndarray, omega: np.ndarray) -> float:
    """RMS width of the intensity marginal Σ_k n_k |ψ_k(ω)|² (normalized); grows with the window for sinc tails."""
    inten = np.einsum("k,wk->w", weights, np.abs(modes) ** 2)
    tot = np.trapezoid(inten, omega)
    if tot <= 0:
        return float("nan")
    p = inten / tot
    mean = float(np.trapezoid(p * omega, omega))
    var = float(np.trapezoid(p * (omega - mean) ** 2, omega))
    return float(np.sqrt(max(var, 0.0)))


def _marginal_width(weights: np.ndarray, modes: np.ndarray, omega: np.ndarray) -> float:
    """Half-width of the central interval holding erf(1/√2) ≈ 68.3 % of the intensity marginal Σ_k n_k |ψ_k(ω)|²: σ for
    a Gaussian marginal, and insensitive to slowly decaying (sinc) tails. The distribution function is the
    antiderivative of a shape-preserving (PCHIP) interpolant of the marginal, monotone for a non-negative one."""
    from scipy.interpolate import PchipInterpolator
    inten = np.einsum("k,wk->w", weights, np.abs(modes) ** 2)
    if not np.any(inten > 0):
        return float("nan")
    om = np.asarray(omega, float)
    fine = np.linspace(om[0], om[-1], 20 * om.size + 1)
    cdf = PchipInterpolator(om, inten).antiderivative()(fine)
    cdf = np.maximum.accumulate(cdf - cdf[0])
    if not cdf[-1] > 0:
        return float("nan")
    lo, hi = np.interp([0.5 * (1.0 - _CORE_FRACTION), 0.5 * (1.0 + _CORE_FRACTION)], cdf / cdf[-1], fine)
    return float(0.5 * (hi - lo))


def gain_dependent_modes(jsa: Callable[[float], np.ndarray], gain: float, omega: Optional[np.ndarray] = None,
                         length: float = 1.0, n_z: int = 60, stride: int = 1,
                         time_ordering: bool = True, typed: bool = False, gain_normalization: str = "dominant") -> dict:
    """Schmidt modes with gain-dependent shapes.

    Parameters
    ----------
    jsa : callable
        ``F(z)`` returning the N×N complex joint spectral amplitude at
        position ``z`` (:func:`gaussian_jsa`, :func:`fiber_fwm_jsa`, or any
        callable with the same contract).  ``F.grid`` is used as the
        frequency grid when ``omega`` is not given.
    gain : float
        Squeezing parameter of the dominant Schmidt mode of the first-order
        solution: ``Γ ∫F dz`` has leading singular value ``gain``, so a
        separable JSA gives ``r = gain`` and a z-independent one
        ``r_k = gain √(λ_k/λ_0)``, on any frequency window.
    gain_normalization : {"dominant", "local"}
        ``"local"`` takes the coupling ``gain / (L ‖F(0)‖)``, which for a
        phase-mismatched JSA depends on the frequency window.
    n_z, stride : int
        Integration steps, and how often to re-diagonalize (``stride > 1``
        skips the singular-value decomposition on intermediate steps; the
        first and last step are always diagonalized).

    Returns
    -------
    dict
        ``"z"``, ``"schmidt_weights"`` λ_k(z) (normalized), ``"r_k"``,
        ``"n_k"``, ``"mode_number"`` K(z) = (Σn)²/Σn², ``"marginal_width"``
        σ(z) (half-width of the central 68.3 % of the spectral marginal) and
        ``"broadening"`` σ(L)/σ(0⁺) (the RMS versions as
        ``"marginal_width_rms"`` and ``"broadening_rms"``), ``"modes"``
        ψ_k(ω, z) for the signal arm, ``"mode_shape_overlap"``
        |⟨ψ_k(0⁺)|ψ_k(L)⟩|² per mode, ``"mode_number_lowgain"`` from the
        singular values of the crystal-integrated F, ``"coupling"`` Γ, and
        ``"bogoliubov_residual"`` max|UU† − VV† − 𝟙|.
    """
    F0 = jsa(0.0)
    N = F0.shape[0]
    om = np.asarray(getattr(jsa, "grid", np.arange(N)), float) if omega is None else np.asarray(omega, float)
    if om.shape[0] != N:
        raise ValueError("the frequency grid must match the JSA dimension")
    dz = length / int(n_z)
    # low-gain reference: in the limit G -> 0 the transfer gives V ∝ ∫F(z)dz, so the
    # reference modes and mode number come from the z-integrated JSA — not from F(0),
    # which would attribute the phase-mismatch structure of the crystal to the gain
    F_int = crystal_averaged_jsa(jsa, length, n_z)
    gamma = gain_coupling(jsa, gain, length, n_z, gain_normalization, F_int=F_int)
    T = np.eye(2 * N, dtype=complex)
    zs, lam, rks, Ks, widths, widths_rms, mode_list = [], [], [], [], [], [], []
    Psi_low, sv0, _ = np.linalg.svd(F_int)
    lam0 = sv0**2 / np.sum(sv0**2)
    K_low = float(1.0 / np.sum(lam0**2))
    width_low = _marginal_width(lam0, Psi_low, om)
    width_rms_low = _marginal_width_rms(lam0, Psi_low, om)

    def diagonalize(z):
        V = T[:N, N:]
        U = T[:N, :N]
        Psi, s, _ = np.linalg.svd(V)                     # columns of Psi: signal-arm Schmidt modes
        n_k = s**2                                        # sinh² r_k
        r_k = np.arcsinh(np.sqrt(np.maximum(n_k, 0.0)))
        w = n_k / np.sum(n_k) if np.sum(n_k) > 0 else n_k
        zs.append(float(z))
        lam.append(w)
        rks.append(r_k)
        mode_list.append(Psi)
        Ks.append(float(np.sum(n_k) ** 2 / np.sum(n_k**2)) if np.sum(n_k**2) > 0 else float("nan"))
        widths.append(_marginal_width(n_k, Psi, om))
        widths_rms.append(_marginal_width_rms(n_k, Psi, om))
        return U, V

    if not time_ordering:
        # exp(Omega_1): the generator is linear in F, so the z-integral of the generator
        # is the generator of the z-averaged joint amplitude
        T = _transfer_step(F_int / length, gamma * length) @ T
        U, V = diagonalize(length)
    for k in range(int(n_z) if time_ordering else 0):
        z_mid = (k + 0.5) * dz
        T = _transfer_step(jsa(z_mid), gamma * dz) @ T
        if k == 0 or (k + 1) % max(int(stride), 1) == 0 or k == int(n_z) - 1:
            U, V = diagonalize((k + 1) * dz)
    resid = float(np.max(np.abs(U @ U.conj().T - V @ V.conj().T - np.eye(N))))
    # gain-induced reshaping: the exit modes against the low-gain modes of the same
    # source and length, so that the trivial z evolution of the JSA is divided out
    psi_last = mode_list[-1]
    n_keep = min(8, N)
    overlap = np.array([float(abs(np.vdot(Psi_low[:, k], psi_last[:, k])) ** 2) for k in range(n_keep)])
    out = {
        "z": np.array(zs), "schmidt_weights": np.array(lam), "r_k": np.array(rks),
        "n_k": np.array([np.sinh(r) ** 2 for r in rks]), "mode_number": np.array(Ks),
        "marginal_width": np.array(widths), "marginal_width_lowgain": width_low,
        "broadening": float(widths[-1] / width_low) if width_low > 0 else float("nan"),
        "marginal_width_rms": np.array(widths_rms), "marginal_width_rms_lowgain": width_rms_low,
        "broadening_rms": float(widths_rms[-1] / width_rms_low) if width_rms_low > 0 else float("nan"),
        "modes": np.array(mode_list), "mode_shape_overlap": overlap,
        "mode_number_lowgain": K_low, "schmidt_weights_lowgain": lam0,
        # the fixed-shape solution at this gain: the low-gain modes with r_k = Γ s_k(∫F dz) (the first-order solution)
        "r_k_fixed_shape": gamma * sv0,
        "photons": float(np.sum(np.sinh(rks[-1]) ** 2)),                       # one arm, as in photons_per_pulse
        "photons_both_arms": float(2.0 * np.sum(np.sinh(rks[-1]) ** 2)),       # signal + idler, as in high_gain_pdc
        "bogoliubov_residual": resid,
        "gain": float(gain), "gain_normalization": gain_normalization, "coupling": float(gamma),
        "grid": om, "time_ordering": bool(time_ordering),
        "scope": ("gain-dependent Schmidt modes from the frequency-domain Bogoliubov transfer; the mode shapes evolve along "
                  "the crystal, so the mode number and the marginal width are functions of gain; z-ordered product of step "
                  "exponentials (time_ordering=False: the first-order Magnus solution); no transverse structure, no loss"),
    }
    if typed:
        from ..results import ModeSpectrum
        return ModeSpectrum.from_gain_dependent(out)
    return out


def fixed_shape_error(jsa: Callable[[float], np.ndarray], gain: float, **kw) -> dict:
    """How far the fixed-shape approximation is from the gain-dependent
    solution at the same gain.

    The fixed-shape solution keeps the low-gain Schmidt modes of the crystal-integrated amplitude and scales their
    squeezing parameters, ``r_k = Γ s_k`` (``r_0 = gain`` with the default gain normalization, the first-order
    solution); it includes gain narrowing, so an exactly fixed-shape source (a z-independent JSA) has its mode number at
    every gain. ``fixed_shape_valid``, the criterion the downstream callers use, judges the shapes: dominant-mode
    overlap > 0.99 and the gain-dependent mode number within 5 % of the fixed-shape one
    (``mode_number_ratio_fixed_shape``)."""
    out = gain_dependent_modes(jsa, gain, **kw)
    n_fix = np.sinh(np.asarray(out["r_k_fixed_shape"], float)) ** 2
    K_fix = float(n_fix.sum() ** 2 / np.sum(n_fix**2)) if np.sum(n_fix**2) > 0 else float(out["mode_number_lowgain"])
    K_gd = float(out["mode_number"][-1])
    ratio = float(K_gd / out["mode_number_lowgain"])
    ratio_fix = float(K_gd / K_fix)
    ov = float(out["mode_shape_overlap"][0])
    return {"mode_number_lowgain": out["mode_number_lowgain"], "mode_number_fixed_shape": K_fix,
            "mode_number_gain_dependent": K_gd, "mode_number_ratio": ratio, "mode_number_ratio_fixed_shape": ratio_fix,
            "dominant_mode_overlap": ov, "broadening": out["broadening"],
            "fixed_shape_valid": bool(ov > 0.99 and abs(ratio_fix - 1.0) < 0.05),
            "photons": out["photons"], "photons_fixed_shape": float(n_fix.sum()), "gain": float(gain)}


def mode_number_vs_gain_dynamic(jsa: Callable[[float], np.ndarray], gains: Sequence[float], **kw) -> dict:
    """Mode number, marginal broadening and dominant-mode overlap versus
    gain — the gain-dependent counterpart of
    :func:`mode_number_vs_gain`."""
    rows = []
    for g in gains:
        o = gain_dependent_modes(jsa, float(g), **kw)
        rows.append({"gain": float(g), "mode_number": float(o["mode_number"][-1]), "broadening": o["broadening"],
                     "dominant_overlap": float(o["mode_shape_overlap"][0]), "photons": o["photons"],
                     "mode_number_lowgain": o["mode_number_lowgain"]})
    return {"rows": rows, "gains": np.asarray(gains, float),
            "mode_number": np.array([r["mode_number"] for r in rows]),
            "broadening": np.array([r["broadening"] for r in rows])}


def double_gaussian_jsa(omega: np.ndarray, pump_sigma: float, phasematch_sigma: float) -> Callable[[float], np.ndarray]:
    """The separable-in-(ω_s±ω_i) JSA whose Schmidt spectrum is the exact
    geometric law of :func:`schmidt_spectrum`:
    ``F ∝ exp[−(ω_s+ω_i)²/(4σ_p²)] exp[−(ω_s−ω_i)²/(4σ_pm²)]`` — the
    closed-form anchor for the low-gain limit of this module."""
    W_s, W_i = np.meshgrid(np.asarray(omega, float), np.asarray(omega, float), indexing="ij")
    env = np.exp(-((W_s + W_i) ** 2) / (4 * pump_sigma**2)) * np.exp(-((W_s - W_i) ** 2) / (4 * phasematch_sigma**2))
    env = env / np.linalg.norm(env)

    def F(z):
        return env.astype(complex)
    F.envelope = env
    F.grid = np.asarray(omega, float)
    return F


def driver_from_source(jsa: Callable[[float], np.ndarray], gain: float, mode_shapes: str = "gain_dependent", **kw):
    """Build a :class:`ultrafastq.drivers.BSVDriver` whose effective mode
    number is that of the source at this gain.

    ``mode_shapes="fixed"`` uses the low-gain Schmidt number (the fixed-shape approximation without gain narrowing),
    ``"gain_dependent"`` the mode number of the evolved modes. Because the driver's intensity law is a gamma law with
    shape ``k = K/2``, its ``g⁽²⁾ = 1 + 2/K`` then becomes a function of gain: a source driven harder is effectively
    fewer-mode and more super-bunched, which propagates into every ensemble observable. ``K`` is fractional in general
    and the driver keeps it.

    The driver also carries the Schmidt weights of the source,
    ``schmidt_weights`` (the photon-number weights of the evolved modes, or
    the low-gain weights for ``"fixed"``; the leading ones holding all but
    1e-6 of the photons, at most 24, renormalized; ``schmidt_weights_dropped``
    the fraction left out), which the representations by an integer number
    of temporal modes (stochastic waveforms, phase-space states) use."""
    from ..drivers import BSVDriver
    if mode_shapes not in ("fixed", "gain_dependent"):
        raise ValueError("mode_shapes must be 'fixed' or 'gain_dependent'")
    out = gain_dependent_modes(jsa, gain, **kw)
    fixed = mode_shapes == "fixed"
    K = float(out["mode_number_lowgain"] if fixed else out["mode_number"][-1])
    drv = BSVDriver(n_modes=K)
    drv.source_gain = float(gain)
    drv.mode_shapes = mode_shapes
    drv.mode_number_lowgain = float(out["mode_number_lowgain"])
    drv.mode_shape_overlap = float(out["mode_shape_overlap"][0])
    w = np.sort(np.asarray(out["schmidt_weights_lowgain"] if fixed else out["schmidt_weights"][-1], float))[::-1]
    w = w[w > 0] / np.sum(w[w > 0])
    m = int(min(24, np.searchsorted(np.cumsum(w), 1.0 - 1e-6) + 1))
    drv.schmidt_weights = w[:m] / np.sum(w[:m])
    drv.schmidt_weights_dropped = float(1.0 - np.sum(w[:m]))
    return drv


def _group_delay(psi: np.ndarray, om: np.ndarray) -> float:
    """Group delay of a spectral mode: ⟨−d arg ψ/dω⟩ weighted by |ψ|²
    (invariant under a global phase)."""
    w = np.abs(psi) ** 2
    if w.sum() <= 0:
        return float("nan")
    phase = np.unwrap(np.angle(psi))
    gd = -np.gradient(phase, om)
    return float(np.trapezoid(w * gd, om) / np.trapezoid(w, om))


def gain_induced_group_delay(jsa: Callable[[float], np.ndarray], gain: float, n_modes: int = 3, **kw) -> dict:
    """Group delay of the leading Schmidt modes at this gain, referred to
    the low-gain modes of the same crystal.

    Time ordering makes the amplified modes accumulate a gain-dependent
    spectral phase, so their group delay shifts as the parametric gain
    rises — the effect measured by Thekkadath *et al.*, Phys. Rev. Lett.
    133, 203601 (2024).  The shift vanishes when the generators commute
    (a z-independent joint amplitude) and when the unordered solution is
    used (``time_ordering=False``)."""
    hi = gain_dependent_modes(jsa, gain, **kw)
    lo = gain_dependent_modes(jsa, 1e-4, **kw)
    om = hi["grid"]
    n = min(int(n_modes), hi["modes"].shape[-1])
    gd_hi = np.array([_group_delay(hi["modes"][-1][:, k], om) for k in range(n)])
    gd_lo = np.array([_group_delay(lo["modes"][-1][:, k], om) for k in range(n)])
    return {"gain": float(gain), "group_delay": gd_hi, "group_delay_lowgain": gd_lo,
            "gain_induced_delay": gd_hi - gd_lo, "dominant_delay": float(gd_hi[0] - gd_lo[0]),
            "time_ordering": bool(kw.get("time_ordering", True)),
            "scope": "group delay of the leading Schmidt modes from the spectral phase; referred to the low-gain modes of the same crystal"}


def twin_beam_degeneracy_report(jsa: Callable[[float], np.ndarray], gain: float, length: float = 1.0,
                                n_z: int = 40, tol: float = 1e-6, gain_normalization: str = "dominant") -> dict:
    """Degeneracy of the Bloch–Messiah spectrum of a physical twin-beam
    source, and the correspondence with its Schmidt spectrum.

    The frequency-domain solver returns one squeezing parameter per Schmidt
    mode; the symplectic decomposition of the same source returns each of
    them twice, because for a non-degenerate (two-arm) process every
    squeezing eigenvalue has multiplicity at least two (Horoshko *et al.*,
    Phys. Rev. A 100, 013837 (2019)).  The supermodes inside each pair are
    fixed by :func:`resolve_twin_beam_basis`.  ``gain`` and
    ``gain_normalization`` as in :func:`gain_dependent_modes`."""
    from ..gaussian_multimode import bloch_messiah_degeneracy, resolve_twin_beam_basis
    from .high_gain import high_gain_pdc
    modes = gain_dependent_modes(jsa, gain, length=length, n_z=n_z, gain_normalization=gain_normalization)
    pdc = high_gain_pdc(jsa, gain, length=length, n_z=n_z, gain_normalization=gain_normalization)
    deg = bloch_messiah_degeneracy(pdc["symplectic"], tol=tol)
    N = modes["modes"].shape[-1]
    res = resolve_twin_beam_basis(pdc["symplectic"], n_signal=N, tol=tol)
    r_svd = np.sort(modes["r_k"][-1])[::-1]
    r_sym = np.sort(np.abs(deg["r"]))[::-1]
    n_cmp = min(4, len(r_svd), len(r_sym) // 2)
    match = float(np.max(np.abs(r_svd[:n_cmp] - r_sym[: 2 * n_cmp: 2]))) if n_cmp else float("nan")
    return {"multiplicities": deg["multiplicities"], "max_multiplicity": deg["max_multiplicity"],
            "pairwise_degenerate": deg["pairwise_degenerate"], "basis_unique": deg["basis_unique"],
            "r_schmidt": r_svd, "r_symplectic": r_sym, "schmidt_vs_symplectic_max_deviation": match,
            "arm_weights": res["arm_weights"], "arm_localized": res["arm_localized"],
            "scope": "twin-beam degeneracy of the symplectic spectrum against the Schmidt spectrum of the same source; the resolved basis is arm localized"}
