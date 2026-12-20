# SPDX-License-Identifier: MIT
"""High-gain parametric down-conversion beyond fixed Schmidt modes (F.1).

The fixed-shape Schmidt picture of :mod:`.source` (``r_k = G √(λ_k/λ_0)``
with the low-gain modes) is exact only when the joint spectral amplitude (JSA) is
separable in the propagation coordinate.  With phase mismatch and
group-velocity mismatch the coupling between signal and idler
frequencies changes along the crystal, and the output Schmidt modes and
their number depend on the gain (Sharapova *et al.* 2020).  This module
integrates the coupled-mode Bogoliubov equations on a frequency grid,

    d/dz a(ω_i) = Γ Σ_j F(ω_i, ω_j; z) b†(ω_j),   d/dz b†(ω_j) = Γ Σ_i F*(ω_i, ω_j; z) a(ω_i),

as a z-ordered product of symplectic maps acting on the quadratures of the
2N modes (N signal + N idler frequencies), which is exact for the linear
(undepleted-pump) problem.  Pump depletion is included at the mean-field
level by reducing Γ(z) with the energy carried away by the generated
photons, and a thermal admixture by a thermal input covariance.
``fiber_fwm_jsa`` gives the JSA of degenerate-pump four-wave mixing in a
fiber (Gaussian pump, phase mismatch from GVM and GVD).

Anchors: a separable rank-one JSA gives one Schmidt mode with squeezing
``r = Γ L ‖F‖`` at every gain (no reshaping); at low gain the Schmidt modes
and weights equal the SVD of the JSA; for a Gaussian JSA with phase
mismatch the mode number decreases with gain.

Gain normalization.  The coupling ``Γ`` is set from the
``gain`` argument so that the crystal-integrated generator ``Γ ∫F dz`` has
leading singular value ``gain``: ``gain`` is the squeezing parameter of the
dominant Schmidt mode in the first-order (time-ordering-neglected)
solution, hence at low gain in the ordered one, and for a z-independent
JSA ``r_k = gain √(λ_k/λ_0)`` at every gain, the convention of
:func:`.source.schmidt_spectrum`.  A separable JSA gives ``r = gain`` as
before.  This is independent of the frequency window and of the grid
spacing once the crystal-averaged amplitude is resolved.  """

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.linalg import expm

from ..gaussian_multimode import MultimodeGaussianState, bloch_messiah

GAIN_NORMALIZATIONS = ("dominant", "local")


def crystal_averaged_jsa(jsa: Callable[[float], np.ndarray], length: float = 1.0, n_z: int = 40) -> np.ndarray:
    """``∫₀^L F(z) dz`` by the midpoint rule on the ``n_z`` steps of the integrators (the generator of the
    first-order, time-ordering-neglected solution, up to the coupling)."""
    dz = float(length) / int(n_z)
    return sum(jsa((k + 0.5) * dz) for k in range(int(n_z))) * dz


def gain_coupling(jsa: Callable[[float], np.ndarray], gain: float, length: float = 1.0, n_z: int = 40,
                  gain_normalization: str = "dominant", F_int: Optional[np.ndarray] = None) -> float:
    """The coupling ``Γ`` of the generator ``Γ F(z)`` for the stated ``gain`` (module docstring).

    ``"dominant"`` (default): ``Γ = gain / s₀(∫F dz)``, the leading singular value of the crystal-integrated amplitude,
    so the dominant Schmidt mode of the first-order solution has ``r = gain``. ``"local"``: ``Γ = gain / (L ‖F(0)‖)``,
    Frobenius norm at the entrance face; window-dependent for a phase-mismatched JSA. ``F_int`` passes a precomputed
    :func:`crystal_averaged_jsa`."""
    if gain_normalization == "local":
        return float(gain) / (float(length) * float(np.linalg.norm(jsa(0.0))))
    if gain_normalization != "dominant":
        raise ValueError(f"gain_normalization must be one of {GAIN_NORMALIZATIONS}, not {gain_normalization!r}")
    F_int = crystal_averaged_jsa(jsa, length, n_z) if F_int is None else F_int
    s0 = float(np.linalg.svd(np.asarray(F_int), compute_uv=False)[0])
    if not s0 > 0.0:
        raise ValueError("the crystal-averaged joint amplitude vanishes: no gain can be defined for it")
    return float(gain) / s0


def gaussian_jsa(omega: np.ndarray, pump_width: float, gvm: float = 0.0, gvd: float = 0.0,
                 length: float = 1.0) -> Callable[[float], np.ndarray]:
    """JSA factory ``F(z)`` for a Gaussian pump: energy conservation
    ``exp[−(ω_s+ω_i)²/(4σ_p²)]`` times the z-dependent phase-mismatch factor
    ``exp[i Δk(ω_s, ω_i) z]`` with ``Δk = gvm (ω_s − ω_i) + gvd (ω_s² + ω_i²)``
    (frequencies relative to the degenerate point, arbitrary units)."""
    W_s, W_i = np.meshgrid(omega, omega, indexing="ij")
    env = np.exp(-(W_s + W_i) ** 2 / (4 * pump_width**2))
    dk = gvm * (W_s - W_i) + gvd * (W_s**2 + W_i**2)
    dw = omega[1] - omega[0]
    env = env / np.sqrt(np.sum(env**2) * dw**2)          # ‖F‖ = 1

    def F(z):
        return env * np.exp(1j * dk * z)
    F.envelope = env
    F.grid = omega
    return F


def fiber_fwm_jsa(omega: np.ndarray, pump_width: float, beta2: float = 0.0, gamma_spm: float = 0.0,
                  length: float = 1.0) -> Callable[[float], np.ndarray]:
    """Degenerate-pump four-wave mixing in a fiber: energy conservation
    ``2ω_p = ω_s + ω_i`` (Gaussian pump of width σ_p), phase mismatch
    ``Δk = β₂(ω_s² + ω_i²)/2 − ... + 2γP`` with the pump-induced self-phase
    term ``gamma_spm``."""
    W_s, W_i = np.meshgrid(omega, omega, indexing="ij")
    env = np.exp(-(W_s + W_i) ** 2 / (2 * pump_width**2))
    dk = 0.5 * beta2 * (W_s**2 + W_i**2) + gamma_spm
    dw = omega[1] - omega[0]
    env = env / np.sqrt(np.sum(env**2) * dw**2)

    def F(z):
        return env * np.exp(1j * dk * z)
    F.envelope = env
    F.grid = omega
    return F


def _step_symplectic(F: np.ndarray, gamma_dz: float) -> np.ndarray:
    """Symplectic map of the two-mode-squeezing generator
    ``da_i/dz = Γ Σ_j F_ij b_j†``, ``db_j†/dz = Γ Σ_i F_ij* a_i`` on the
    quadratures ordered (x_a1, p_a1, …, x_b1, p_b1, …): with F = f_r + i f_i,
    x_a' = Γ(f_r x_b + f_i p_b), p_a' = Γ(f_i x_b − f_r p_b),
    x_b' = Γ(f_r x_a + f_i p_a), p_b' = Γ(f_i x_a − f_r p_a)."""
    N = F.shape[0]
    n = 2 * N
    G = np.zeros((2 * n, 2 * n))
    for i in range(N):
        for j in range(N):
            fr, fi = np.real(F[i, j]), np.imag(F[i, j])
            xa, pa, xb, pb = 2 * i, 2 * i + 1, n + 2 * j, n + 2 * j + 1
            G[xa, xb] += fr
            G[xa, pb] += fi
            G[pa, xb] += fi
            G[pa, pb] += -fr
            G[xb, xa] += fr
            G[xb, pa] += fi
            G[pb, xa] += fi
            G[pb, pa] += -fr
    return expm(gamma_dz * G)


def _is_symplectic(S: np.ndarray, tol: float = 1e-8) -> bool:
    n = S.shape[0] // 2
    Om = np.zeros((2 * n, 2 * n))
    for k in range(n):
        Om[2 * k, 2 * k + 1] = 1.0
        Om[2 * k + 1, 2 * k] = -1.0
    return bool(np.max(np.abs(S @ Om @ S.T - Om)) < tol)


def high_gain_pdc(jsa: Callable[[float], np.ndarray], gain: float, length: float = 1.0, n_z: int = 40,
                  pump_depletion: bool = False, pump_photons: Optional[float] = None,
                  thermal_n: float = 0.0, time_ordering: bool = True, gain_normalization: str = "dominant") -> dict:
    """Integrate the coupled-mode equations over the crystal.

    ``time_ordering=True`` (default) forms the ordered product of step
    exponentials, which converges to the time-ordered solution
    ``T = 𝒯exp∫A(z)dz``.  ``time_ordering=False`` returns the
    time-ordering-neglected solution ``exp(Ω₁)`` with
    ``Ω₁ = ∫A(z)dz`` — a single exponential of the z-averaged generator,
    which is exact only when the generators at different z commute (a
    z-independent joint amplitude).  :func:`magnus_correction` quantifies
    the difference through the second Magnus term.

    Parameters
    ----------
    jsa : callable
        ``F(z)`` returning the N×N complex JSA at position z (from
        :func:`gaussian_jsa` or :func:`fiber_fwm_jsa`).
    gain : float
        Squeezing parameter of the dominant Schmidt mode of the first-order
        solution (module docstring): a separable (rank-one) JSA produces a
        single two-mode squeezer with parameter ``gain``, a z-independent
        one ``r_k = gain √(λ_k/λ_0)``.
    gain_normalization : {"dominant", "local"}
        ``"local"`` is the coupling ``gain / (L ‖F(0)‖)``, which depends on the frequency window for a
        phase-mismatched JSA.
    pump_depletion : bool
        Reduce Γ(z) by ``√(1 − N_gen(z)/N_pump)`` (mean-field energy
        conservation; needs ``pump_photons``).
    thermal_n : float
        Thermal photons per mode at the input.

    Returns
    -------
    dict with the output ``state`` (2N-mode Gaussian), the Bloch–Messiah
    squeezing parameters ``r_k`` of the output, the effective mode number
    ``K = (Σ sinh²r_k)²/Σ sinh⁴r_k``, total photons, the low-gain SVD
    weights and mode number of the JSA, and the pump depletion fraction.
    """
    F0 = jsa(0.0)
    N = F0.shape[0]
    dz = length / n_z
    S = np.eye(4 * N)
    F_int = crystal_averaged_jsa(jsa, length, n_z)
    gamma = gain_coupling(jsa, gain, length, n_z, gain_normalization, F_int=F_int)   # separable JSA → single r = gain
    n_gen = 0.0
    depletion = 1.0
    cov0 = 0.5 * (2 * thermal_n + 1.0) * np.eye(4 * N)
    if not time_ordering:
        # exp(Ω₁): the quadrature generator is linear in F, so the integral of the
        # generator is the generator of the z-averaged joint amplitude
        S = _step_symplectic(F_int / length, gamma * length)
    for k in range(n_z if time_ordering else 0):
        z = (k + 0.5) * dz
        g_eff = gamma * depletion
        S = _step_symplectic(jsa(z), g_eff * dz) @ S
        if pump_depletion and pump_photons:
            cov = S @ cov0 @ S.T
            n_gen = 0.5 * (np.trace(cov) - 2 * N) / 2.0          # photons per (a+b)/2 … total generated pairs
            depletion = float(np.sqrt(max(1.0 - n_gen / pump_photons, 0.0)))
    if not _is_symplectic(S):
        raise RuntimeError("accumulated map is not symplectic; reduce dz")
    cov = S @ cov0 @ S.T
    state = MultimodeGaussianState(np.zeros(4 * N), cov)
    _, D, _ = bloch_messiah(S)
    r_all = np.abs(np.log(np.diag(D)[0::2]))
    r_k = np.sort(r_all)[::-1]
    r_k = r_k[r_k > 1e-9]
    # Bloch–Messiah pairs the two-mode squeezers into two equal single-mode
    # squeezers; each Schmidt pair appears twice
    r_pairs = r_k[0::2] if len(r_k) > 1 else r_k
    n_k = np.sinh(r_pairs) ** 2
    K = float(n_k.sum() ** 2 / np.sum(n_k**2)) if n_k.sum() > 0 else float("nan")
    # low-gain reference: SVD of the (z-averaged) JSA
    sv = np.linalg.svd(F_int / length, compute_uv=False)
    lam = sv / np.sqrt(np.sum(sv**2))
    K0 = float(1.0 / np.sum(lam**4))
    return {"state": state, "symplectic": S, "r_k": r_pairs, "mode_number": K, "mode_number_low_gain": K0,
            "schmidt_weights_low_gain": lam, "photons": float(2 * np.sum(np.sinh(r_pairs) ** 2)) if len(r_pairs) else 0.0,
            "gain": float(gain), "pump_depletion_fraction": float(1.0 - depletion**2),
            "thermal_n": float(thermal_n), "n_modes_per_arm": N, "time_ordering": bool(time_ordering),
            "gain_normalization": gain_normalization, "coupling": float(gamma)}


def magnus_correction(jsa: Callable[[float], np.ndarray], gain: float, length: float = 1.0, n_z: int = 40,
                      gain_normalization: str = "dominant") -> dict:
    """Second Magnus term of the coupled-mode evolution and its size.

    For ``dT/dz = A(z)T`` with ``A(z) = Γ M(z)``, ``M = [[0, F], [F†, 0]]``
    in the ``(a, b†)`` basis, the exact solution is ``T(L) = exp(Ω)`` with
    the Magnus series ``Ω = Ω₁ + Ω₂ + …``,

        Ω₁ = ∫₀^L A(z) dz ,
        Ω₂ = ½ ∫₀^L dz₁ ∫₀^{z₁} dz₂ [A(z₁), A(z₂)] .

    ``Ω₂`` vanishes identically when the generators commute (a z-independent
    joint amplitude), and grows linearly with gain relative to ``Ω₁``
    because ``Ω₁ ∝ Γ`` and ``Ω₂ ∝ Γ²``.  The returned ``magnus_ratio``
    ``‖Ω₂‖/‖Ω₁‖`` is the validity number of the time-ordering-neglected
    treatment; ``ordering_negligible`` applies the 10 % criterion
    (Quesada and Sipe; Christ, Brecht, Mauerer, Silberhorn, New J. Phys.
    15, 053038 (2013)).  ``gain`` and ``gain_normalization`` as in
    :func:`high_gain_pdc`."""
    F0 = jsa(0.0)
    N = F0.shape[0]
    dz = length / int(n_z)
    gamma = gain_coupling(jsa, gain, length, n_z, gain_normalization)
    zs = (np.arange(n_z) + 0.5) * dz

    def A(z):
        F = jsa(z)
        M = np.zeros((2 * N, 2 * N), complex)
        M[:N, N:] = F
        M[N:, :N] = F.conj().T
        return gamma * M
    As = [A(z) for z in zs]
    Om1 = sum(As) * dz
    Om2 = np.zeros((2 * N, 2 * N), complex)
    for i in range(n_z):
        for j in range(i):
            Om2 += (As[i] @ As[j] - As[j] @ As[i]) * dz * dz
    Om2 *= 0.5
    n1 = float(np.linalg.norm(Om1))
    n2 = float(np.linalg.norm(Om2))
    ratio = n2 / n1 if n1 > 0 else 0.0
    return {"omega1": Om1, "omega2": Om2, "norm_omega1": n1, "norm_omega2": n2,
            "magnus_ratio": float(ratio), "ordering_negligible": bool(ratio < 0.1), "gain": float(gain),
            "scope": "second-order Magnus estimate of the time-ordering correction in the (a, b-dagger) mode basis"}


def time_ordering_report(jsa: Callable[[float], np.ndarray], gain: float, length: float = 1.0, n_z: int = 40,
                         gain_normalization: str = "dominant") -> dict:
    """Compare the time-ordered solution with the single-exponential
    approximations exp(Ω₁) and exp(Ω₁ + Ω₂).

    Returns the transfer-matrix distances ``error_first_order`` and
    ``error_magnus2`` — the second must be the smaller of the two whenever
    the expansion is meaningful — together with the photon numbers of the
    ordered and unordered solutions.  ``gain`` and ``gain_normalization``
    as in :func:`high_gain_pdc`."""
    from scipy.linalg import expm
    m = magnus_correction(jsa, gain, length, n_z, gain_normalization)
    F0 = jsa(0.0)
    N = F0.shape[0]
    dz = length / int(n_z)
    gamma = gain_coupling(jsa, gain, length, n_z, gain_normalization)
    T = np.eye(2 * N, dtype=complex)
    for k in range(n_z):
        F = jsa((k + 0.5) * dz)
        M = np.zeros((2 * N, 2 * N), complex)
        M[:N, N:] = F
        M[N:, :N] = F.conj().T
        T = expm(gamma * dz * M) @ T
    T1 = expm(m["omega1"])
    T2 = expm(m["omega1"] + m["omega2"])
    scale = float(np.linalg.norm(T))
    ord_out = high_gain_pdc(jsa, gain, length=length, n_z=n_z, time_ordering=True, gain_normalization=gain_normalization)
    unord = high_gain_pdc(jsa, gain, length=length, n_z=n_z, time_ordering=False, gain_normalization=gain_normalization)
    return {"magnus_ratio": m["magnus_ratio"], "ordering_negligible": m["ordering_negligible"],
            "error_first_order": float(np.linalg.norm(T - T1) / scale),
            "error_magnus2": float(np.linalg.norm(T - T2) / scale),
            "photons_time_ordered": ord_out["photons"], "photons_unordered": unord["photons"],
            "photon_ratio": float(unord["photons"] / ord_out["photons"]) if ord_out["photons"] > 0 else float("nan"),
            "mode_number_time_ordered": ord_out["mode_number"], "mode_number_unordered": unord["mode_number"]}


def mode_number_vs_gain(jsa: Callable, gains: np.ndarray, **kw) -> dict:
    """Mode number and dominant squeezing parameter of :func:`high_gain_pdc` over ``gains`` (keywords, among them
    ``gain_normalization``, are passed on)."""
    Ks, rmax = [], []
    for g in gains:
        out = high_gain_pdc(jsa, float(g), **kw)
        Ks.append(out["mode_number"])
        rmax.append(out["r_k"][0] if len(out["r_k"]) else 0.0)
    return {"gains": np.asarray(gains, float), "mode_number": np.array(Ks), "r_max": np.array(rmax),
            "mode_number_low_gain": high_gain_pdc(jsa, float(gains[0]), **kw)["mode_number_low_gain"]}
