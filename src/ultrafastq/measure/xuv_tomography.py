# SPDX-License-Identifier: MIT
"""SFA-level quantum streaking (D.3) and XUV homodyne/parity tomography (D.4).

**SFA streaking with a quantum vector potential.**  Beyond the linear
momentum-shift model, the strong-field-approximation streaking amplitude
for an XUV pulse ``E_X(t)`` and a dressing vector potential ``A(t)`` is

    a(p, τ) = −i ∫ dt E_X(t − τ) d(p + A(t)) exp{ i ∫_t^∞ [ (p + A(t'))²/2 + I_p ] dt' },

which contains the quadratic ``A²`` phase, the finite XUV duration and
chirp, and any few-cycle, multimode dressing waveform.  A *quantum*
dressing field enters through its phase-space distribution: the Gaussian
state's quadratures are sampled (Wigner sampling, exact for the moments of
Gaussian states), each sample defines a classical ``A(t)``, and the
spectrogram is the sample average of ``|a(p, τ)|²``
(:func:`sfa_streaking_spectrogram`).  :func:`retrieve_from_spectrogram`
performs the FROG-CRAB-type retrieval used elsewhere in the library — the
first and second moments of the momentum distribution at each delay — and
returns the retrieved minimum quadrature variance, so that the bias of the
linear Gaussian model against the SFA-level spectrogram can be quantified
as a function of XUV duration.

**XUV homodyne with mode matching and LO noise.**
:func:`xuv_homodyne_distribution` gives the measured quadrature
distribution of an LCoG state: the mode overlap ``ξ`` with the local
oscillator and the detection efficiency act as loss ``η = ξ²η_det``, LO
amplitude noise scales the outcome, LO phase noise averages over the
measured quadrature angle.  :func:`displaced_parity_reconstruction`
simulates the Wigner-function reconstruction from the displaced parity,
``⟨D(α)ΠD†(α)⟩ = π W(x, p)`` with ``x + ip = √2 α`` in the library's
quadratures (vacuum ``W(0, 0) = 1/π``; the same as ``(2/π)⟨…⟩`` in the
``d²α`` normalization), with finite shots and detector efficiency (which
maps the reconstruction onto the lossy state's Wigner function).  :func:`heralded_xuv_photon`
characterizes a heralded harmonic photon: photon-number distribution,
``g²(0)``, homodyne distribution and Wigner minimum after efficiency.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# D.3
# ---------------------------------------------------------------------------

def _hydrogenic_dipole(v: np.ndarray, Ip: float) -> np.ndarray:
    k = np.sqrt(2 * Ip)
    return 1j * 2 ** 3.5 * k ** 2.5 * v / (np.pi * (v**2 + k**2) ** 3)


def _sfa_integrand(p_grid: np.ndarray, t: np.ndarray, A: np.ndarray, Ip: float) -> np.ndarray:
    """``d(p + A(t)) exp{i ∫_t^∞ [(p + A)²/2 + I_p] dt'}`` on (p, t): the part of the SFA integrand that does not
    depend on the XUV pulse (nor on the delay)."""
    dt = t[1] - t[0]
    p = np.asarray(p_grid, float)[:, None]
    v = p + A[None, :]
    phase_int = np.cumsum((0.5 * v**2 + Ip)[:, ::-1], axis=1)[:, ::-1] * dt      # ∫_t^∞
    return _hydrogenic_dipole(v, Ip) * np.exp(1j * phase_int)


def sfa_streaking_amplitude(p_grid: np.ndarray, t: np.ndarray, E_xuv: np.ndarray, A: np.ndarray, Ip: float) -> np.ndarray:
    """a(p) for one dressing waveform A(t) (vectorized over p); ``E_xuv`` of shape (n_t,) gives (n_p,), and one XUV
    field per delay, (n_delays, n_t), gives (n_delays, n_p) from one evaluation of the delay-free integrand."""
    dt = t[1] - t[0]
    M = _sfa_integrand(p_grid, t, A, Ip)
    E_xuv = np.asarray(E_xuv)
    if E_xuv.ndim == 1:
        return -1j * np.sum(E_xuv[None, :] * M, axis=1) * dt
    return -1j * (E_xuv @ M.T) * dt


def sample_vector_potentials(state, omega: float, t: np.ndarray, coupling: float, n_samples: int,
                             rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Wigner samples of a single-mode Gaussian dressing state as classical
    vector potentials ``A(t) = κ [x cos ωt + p sin ωt] = κ X_{ωt}`` (coupling κ sets
    the vector potential per quadrature unit; the mean field is included).

    This is the convention of :func:`ultrafastq.quantum_streaking.streaking_trace`: the mode's vector potential is
    ``A(t) = A₁(a e^{−iωt} + a† e^{iωt}) = κ X̂_{ωt}`` with ``κ = √2 A₁``
    (:func:`ultrafastq.quantum_streaking.coupling_from_mode_volume`), its field ``E = −∂A/∂t = ωκ X̂_{ωt−π/2}``, and a
    coherent state ``α = |α|e^{iφ}`` has ``⟨A(t)⟩ = √2 κ|α| cos(ωt − φ)``."""
    rng = np.random.default_rng(0) if rng is None else rng
    xp = rng.multivariate_normal(np.asarray(state.mean, float), np.asarray(state.cov, float), size=int(n_samples))
    return coupling * (xp[:, [0]] * np.cos(omega * t)[None, :] + xp[:, [1]] * np.sin(omega * t)[None, :])


def sfa_streaking_spectrogram(state, delays: np.ndarray, p_grid: np.ndarray, omega: float = 0.057,
                              coupling: float = 0.08, Ip: float = 0.5, xuv_duration: float = 4.0,
                              xuv_center_energy: float = 2.5, xuv_chirp: float = 0.0, n_samples: int = 100,
                              t_window: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None) -> dict:
    """SFA streaking spectrogram of a Gaussian dressing state (Wigner sampling).

    Returns ``"spectrogram"`` (n_delays × n_p, sample average), the
    per-delay ``"mean_p"``/``"var_p"`` of the momentum distribution, the
    classical (mean-field) spectrogram and the samples' vector potentials.
    Units: a.u.; ``xuv_duration`` is the rms duration of the XUV
    intensity (the field envelope is ``exp(−t²/4σ²)``), ``xuv_chirp`` its
    linear chirp rate (a.u.⁻²).

    **Conventions** (those of :func:`ultrafastq.quantum_streaking.streaking_trace`). The delay τ is the centre of the
    XUV pulse, ``E_X(t − τ)``, on the time axis of the dressing field; ``p`` is the final (canonical) momentum along the
    polarization; the electron has charge −1, so its kinetic momentum is ``p + A(t)`` with the library's ``A = −∫E dt``,
    and an electron born at τ with ``p₀ = √(2(ω_X − I_p))`` leaves with ``p₀ − A(τ)``. The dressing mode's vector
    potential is ``A(t) = κ X̂_{ωt}`` (:func:`sample_vector_potentials`), so the mean momentum is ``p₀ − κ B ⟨X̂_{ωτ}⟩``
    (``B = e^{−ω²σ²/2}`` the blur factor of the finite XUV pulse), as in the linear model.

    **Run time.** The phase integral ``∫_t^∞ (p + A)²/2 dt'`` does not depend on the delay, so every Wigner sample costs
    one evaluation of the integrand on (p, t) and one matrix product with the XUV fields of all delays: 1.3 s for 16
    delays × 200 momenta × 100 samples at the default 1200 time points, against 19 s when the integrand was evaluated
    again for every delay (0.4 s against 3.2 s for 8 × 61 × 100).

    **The width oscillates at 2ω even for a coherent dressing field.**  The
    electrons are born over the XUV pulse, and the vector potential changes
    across their birth times: for ``A(t) = −A₀ cos ωt`` and Gaussian birth
    times of rms σ = ``xuv_duration`` around τ, the momentum variance gains
    the classical streaking blur

        Var_t[A] = ½A₀²(1 − e^{−ω²σ²}) + ½A₀²(e^{−2ω²σ²} − e^{−ω²σ²}) cos 2ωτ,

    largest where A crosses zero (the field is strongest).  It is the
    ``var_p_blur`` of :func:`ultrafastq.quantum_streaking.streaking_trace`
    with ``wavepacket=dict(tau_e=xuv_duration)``, and the classical
    spectrogram carries it as well.  The quantum fluctuations of a coherent
    field only add a flat κ²/2 (checked in the tests to a few percent for
    σ = 4-8 a.u., |α| = 2-4, κ = 0.08).  A vacuum-units retrieval therefore
    shows a 2ω-modulated "quadrature variance" for coherent light: see
    :func:`retrieve_from_spectrogram`, which also returns the variance in
    excess of the classical spectrogram, and certify squeezing against a
    coherent reference taken with the same pulse
    (:func:`ultrafastq.expdata.certify_against_calibration`).  Release
    2.29.0 documents this; the computation is unchanged.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    T = 2 * np.pi / omega
    t = np.linspace(-1.5 * T, 1.5 * T, 1200) if t_window is None else np.asarray(t_window, float)
    A_s = sample_vector_potentials(state, omega, t, coupling, n_samples, rng)
    A_cl = coupling * (state.mean[0] * np.cos(omega * t) + state.mean[1] * np.sin(omega * t))
    p_grid = np.asarray(p_grid, float)
    s = t[None, :] - np.asarray(delays, float)[:, None]                 # time from the XUV centre, (n_delays, n_t)
    E_x = np.exp(-(s**2) / (4 * xuv_duration**2)) * np.cos(xuv_center_energy * s + 0.5 * xuv_chirp * s**2)
    S = np.zeros((len(delays), len(p_grid)))
    for k in range(n_samples):
        S += np.abs(sfa_streaking_amplitude(p_grid, t, E_x, A_s[k], Ip)) ** 2
    S /= n_samples
    S_cl = np.abs(sfa_streaking_amplitude(p_grid, t, E_x, A_cl, Ip)) ** 2
    norm = np.trapezoid(S, p_grid, axis=1)
    mean_p = np.trapezoid(S * p_grid, p_grid, axis=1) / norm
    var_p = np.trapezoid(S * (p_grid[None, :] - mean_p[:, None]) ** 2, p_grid, axis=1) / norm
    return {"delays": np.asarray(delays, float), "p_grid": p_grid, "spectrogram": S, "classical_spectrogram": S_cl,
            "mean_p": mean_p, "var_p": var_p, "omega": float(omega), "coupling": float(coupling), "Ip": float(Ip),
            "xuv_duration": float(xuv_duration), "n_samples": int(n_samples), "vector_potentials": A_s,
            "scope": "SFA amplitude with sampled classical A(t) (Wigner sampling of the Gaussian dressing state); "
                     "single active electron, hydrogenic dipole, no Coulomb effects on the continuum electron"}


def retrieve_from_spectrogram(spec: dict, envelope_flat: bool = True) -> dict:
    """FROG-CRAB-type moment retrieval on the sampled spectrogram: fit
    ``var_p(τ) = c₀ + c₂ cos 2ωτ + s₂ sin 2ωτ`` and ``mean_p(τ)`` at ω, and
    convert to the dressing-quadrature variances with the known κ (the
    vacuum-units retrieval of the linear model).  The intrinsic width σ₀²
    of the XUV bandwidth is not removed (``"..._plus_floor"``), and neither
    is the classical streaking blur of a finite XUV pulse, which modulates
    the width at 2ω for any bright field, coherent light included
    (:func:`sfa_streaking_spectrogram`).

    When ``spec`` holds the mean-field ``"classical_spectrogram"`` (as the
    output of :func:`sfa_streaking_spectrogram` does), the same fit is made
    on it: ``"classical_offset"`` and ``"classical_modulation"`` give the
    classical part of the width (σ₀² and the blur), and
    ``"excess_quadrature_variance_min"``/``"_max"`` the quadrature
    variances from the excess over it, ``(Δc₀ ∓ |Δc₂ω|)/κ²``: the quantum
    part that the linear model's quadrature variance describes (½ for a
    coherent field).  They are Monte-Carlo estimates over the Wigner
    samples: sampling noise adds a spurious 2ω amplitude, which lowers the
    minimum (by about 0.05-0.1 with 40-60 samples at κ = 0.08).  Release
    2.29.0 adds these keys; the earlier docstring's statement that σ₀² is
    subtracted was wrong.

    The width fits carry an ω term as well (``"var_p_omega_component"``):
    a momentum window that cuts the spectrum of a short pulse gives the
    width an ω component, which, on delays that do not cover whole periods
    evenly (``linspace(0, T, n)`` repeats the phase 0), leaks into the 2ω
    amplitude of a three-term fit (24-as XUV,
    window 1.4-3.0 a.u.: 4.4e-3 instead of 1.2e-3).
    """
    tau, w, k2 = spec["delays"], spec["omega"], spec["coupling"] ** 2
    v = spec["var_p"]
    A2 = np.column_stack([np.ones_like(tau), np.cos(2 * w * tau), np.sin(2 * w * tau), np.cos(w * tau), np.sin(w * tau)])
    c0, c2, s2, c1, s1 = np.linalg.lstsq(A2, v, rcond=None)[0]
    amp = np.hypot(c2, s2)
    A1 = np.column_stack([np.cos(w * tau), np.sin(w * tau), np.ones_like(tau)])
    a1, b1, _ = np.linalg.lstsq(A1, spec["mean_p"], rcond=None)[0]
    out = {"var_p_offset": float(c0), "var_p_modulation": float(amp), "var_p_omega_component": float(np.hypot(c1, s1)),
           "mean_p_amplitude": float(np.hypot(a1, b1)),
           "quadrature_variance_min_plus_floor": float((c0 - amp) / k2),
           "quadrature_variance_max_plus_floor": float((c0 + amp) / k2),
           "modulation_depth": float(amp / c0) if c0 > 0 else float("nan")}
    if "classical_spectrogram" in spec and "p_grid" in spec:
        p = np.asarray(spec["p_grid"], float)
        S = np.asarray(spec["classical_spectrogram"], float)
        norm = np.trapezoid(S, p, axis=1)
        m = np.trapezoid(S * p, p, axis=1) / norm
        v_cl = np.trapezoid(S * (p[None, :] - m[:, None]) ** 2, p, axis=1) / norm
        k0, k2c, k2s = np.linalg.lstsq(A2, v_cl, rcond=None)[0][:3]
        d0, d_amp = c0 - k0, np.hypot(c2 - k2c, s2 - k2s)
        out.update({"classical_offset": float(k0), "classical_modulation": float(np.hypot(k2c, k2s)),
                    "excess_quadrature_variance_min": float((d0 - d_amp) / k2),
                    "excess_quadrature_variance_max": float((d0 + d_amp) / k2)})
    return out


# ---------------------------------------------------------------------------
# D.4
# ---------------------------------------------------------------------------

def xuv_homodyne_distribution(state, x_grid: np.ndarray, lo_phase: float = 0.0, mode_overlap: float = 1.0,
                              detection_efficiency: float = 1.0, lo_amplitude_noise: float = 0.0,
                              lo_phase_noise: float = 0.0, n_phase_samples: int = 21) -> dict:
    """Measured quadrature distribution of an LCoG state under XUV homodyne
    detection: loss ``η = ξ²η_det`` (mode overlap ξ), quadrature angle
    ``lo_phase`` averaged over Gaussian LO phase noise, outcomes scaled by
    ``(1 + ε)`` with Gaussian LO amplitude noise ε (as a mixture)."""
    eta = float(mode_overlap) ** 2 * float(detection_efficiency)
    st = state.loss(eta) if eta < 1.0 else state
    x_grid = np.asarray(x_grid, float)
    phases = (np.array([lo_phase]) if lo_phase_noise <= 0
              else lo_phase + lo_phase_noise * np.linspace(-3, 3, n_phase_samples))
    wts = (np.ones(1) if lo_phase_noise <= 0 else np.exp(-0.5 * np.linspace(-3, 3, n_phase_samples) ** 2))
    wts = wts / wts.sum()
    dist = np.zeros_like(x_grid)
    v = np.linspace(-8, 8, 321) + 0.0
    for ph, wgt in zip(phases, wts):
        R = np.array([[np.cos(ph), np.sin(ph)], [-np.sin(ph), np.cos(ph)]])
        rot = st.apply_symplectic(R)
        # marginal over p of the rotated Wigner function on a grid relative to the origin
        xs = x_grid - rot.origin[0]
        W = rot.wigner(xs + rot.origin[0], v + rot.origin[1])
        marg = np.trapezoid(W, v, axis=1)
        dist += wgt * marg
    if lo_amplitude_noise > 0:
        # outcome x' = x(1+ε): mixture over ε
        eps = lo_amplitude_noise * np.linspace(-3, 3, n_phase_samples)
        wa = np.exp(-0.5 * np.linspace(-3, 3, n_phase_samples) ** 2)
        wa /= wa.sum()
        mixed = np.zeros_like(dist)
        for e, wgt in zip(eps, wa):
            mixed += wgt * np.interp(x_grid / (1 + e), x_grid, dist) / (1 + e)
        dist = mixed
    norm = np.trapezoid(dist, x_grid)
    dist = dist / norm if norm > 0 else dist
    mean = float(np.trapezoid(dist * x_grid, x_grid))
    var = float(np.trapezoid(dist * (x_grid - mean) ** 2, x_grid))
    return {"x": x_grid, "distribution": dist, "mean": mean, "variance": var,
            "effective_efficiency": eta, "squeezing_db": float(-10 * np.log10(2 * var)) if var > 0 else float("nan")}


def displaced_parity_reconstruction(state, alpha_grid: np.ndarray, n_shots: int = 2000, efficiency: float = 1.0,
                                    rng: Optional[np.random.Generator] = None) -> dict:
    """Simulated Wigner reconstruction by displaced parity measurements:
    at each displacement α the parity ⟨Π⟩ = π W(x, p) (``x = √2 Re α``,
    ``p = √2 Im α``, the library's quadratures, in which the vacuum has
    W(0, 0) = 1/π; equivalently (π/2) W(α) with W normalized over d²α) is
    estimated from ``n_shots`` binary outcomes (p_even = (1 + ⟨Π⟩)/2); a
    detector efficiency η < 1 reconstructs the Wigner function of the
    lossy state. ``W_reconstructed`` and ``se`` are in the (x, p)
    normalization of ``W_true``. """
    rng = np.random.default_rng(0) if rng is None else rng
    st = state.loss(efficiency) if efficiency < 1.0 else state
    alpha_grid = np.asarray(alpha_grid, complex)
    W_true = np.array([st.wigner(np.array([np.sqrt(2) * a.real]), np.array([np.sqrt(2) * a.imag]))[0, 0] for a in alpha_grid])
    parity = np.clip(np.pi * W_true, -1.0, 1.0)
    p_even = 0.5 * (1.0 + parity)
    k = rng.binomial(int(n_shots), p_even)
    parity_hat = 2.0 * k / n_shots - 1.0
    W_hat = parity_hat / np.pi
    se = 2.0 * np.sqrt(p_even * (1 - p_even) / n_shots) / np.pi
    return {"alpha": alpha_grid, "W_true": W_true, "W_reconstructed": W_hat, "se": se,
            "negativity_certified": bool(np.any(W_hat + 3 * se < 0)),
            "min_W_reconstructed": float(W_hat.min()), "n_shots": int(n_shots), "efficiency": float(efficiency)}


def _fock_diagonal_after_loss(pn: np.ndarray, eta: float) -> np.ndarray:
    """Photon-number distribution of a Fock-diagonal state after a pure loss of transmission ``eta`` (binomial
    thinning, P'(k) = sum_n P(n) C(n, k) eta^k (1 - eta)^(n - k))."""
    from scipy.stats import binom
    pn = np.asarray(pn, float)
    if eta >= 1.0:
        return pn.copy()
    n = np.arange(pn.size)
    return pn @ binom.pmf(n[None, :], n[:, None], float(eta))


def _hermite_functions(x: np.ndarray, n_max: int) -> np.ndarray:
    """Fock-state wave functions psi_n(x), n = 0..n_max, in the library's quadratures (vacuum variance 1/2):
    psi_0 = pi^(-1/4) e^(-x^2/2), psi_(n+1) = sqrt(2/(n+1)) x psi_n - sqrt(n/(n+1)) psi_(n-1)."""
    x = np.asarray(x, float)
    psi = np.zeros((int(n_max) + 1, x.size))
    psi[0] = np.pi ** -0.25 * np.exp(-0.5 * x**2)
    if n_max >= 1:
        psi[1] = np.sqrt(2.0) * x * psi[0]
    for k in range(1, int(n_max)):
        psi[k + 1] = np.sqrt(2.0 / (k + 1)) * x * psi[k] - np.sqrt(k / (k + 1)) * psi[k - 1]
    return psi


def heralded_xuv_photon(eta_total: float = 0.5, r: float = 0.6, herald_efficiency: float = 0.6,
                        x_grid: Optional[np.ndarray] = None) -> dict:
    """Characterization of a heralded harmonic single photon: heralded
    photon statistics (twin-beam supermode model), ``g²(0)``, the homodyne
    quadrature distribution after the total detection efficiency, and the
    Wigner function at the origin of the lossy state.

    The heralded state of the twin-beam model (:func:`ultrafastq.hhg_click_statistics.heralded_interorder_stats`, one
    count on the herald with efficiency ``herald_efficiency``) is diagonal in the Fock basis, ρ = Σ P(n)|n⟩⟨n|, with
    P(0) = 0 and the multi-photon contamination of the pair source. A loss η = ``eta_total`` keeps it diagonal (binomial
    thinning), so its homodyne distribution is ``P(x) = Σ P'(k) ψ_k(x)²`` and its Wigner function at the origin is
    ``W(0) = Σ P'(k)(−1)^k/π = Σ P(n)(1 − 2η)^n/π``: never negative for η ≤ ½, and negative above when the single-photon
    term dominates, as in this model. ``"homodyne"``, ``"wigner_origin_after_loss"`` and ``"negative_after_loss"``
    describe this heralded state; the same quantities for an ideal |1⟩ after the same loss are returned as
    ``"ideal_fock_homodyne"``, ``"ideal_fock_wigner_origin_after_loss"`` (= (1 − 2η)/π) and
    ``"ideal_fock_negative_after_loss"``.
    """
    from ..hhg_click_statistics import heralded_interorder_stats, photon_statistics
    from ..nongaussian import SumOfGaussians

    her = heralded_interorder_stats(r=r, herald_n=1, eta_a=1.0, eta_b=herald_efficiency)
    pn_full = np.asarray(her["p_conditional"], float)
    pn = pn_full[:40]
    stats = photon_statistics(pn)
    x_grid = np.linspace(-4, 4, 201) if x_grid is None else np.asarray(x_grid, float)
    # the heralded state after the loss
    lossy_pn = _fock_diagonal_after_loss(pn_full, eta_total)
    W0 = float(np.sum(lossy_pn * (-1.0) ** np.arange(lossy_pn.size)) / np.pi)
    dist = lossy_pn @ _hermite_functions(x_grid, lossy_pn.size - 1) ** 2
    norm = np.trapezoid(dist, x_grid)
    dist = dist / norm if norm > 0 else dist
    mean = float(np.trapezoid(dist * x_grid, x_grid))
    var = float(np.trapezoid(dist * (x_grid - mean) ** 2, x_grid))
    hom = {"x": x_grid, "distribution": dist, "mean": mean, "variance": var, "effective_efficiency": float(eta_total),
           "squeezing_db": float(-10 * np.log10(2 * var)) if var > 0 else float("nan")}
    # an ideal single photon after the same loss
    fock = SumOfGaussians.fock1()
    hom_ideal = xuv_homodyne_distribution(fock, x_grid, detection_efficiency=eta_total)
    lossy = fock.loss(eta_total) if eta_total < 1 else fock
    W0_ideal = float(lossy.wigner(np.array([0.0]), np.array([0.0]))[0, 0])
    return {"p_n": pn, "g2": stats.get("g2", float("nan")), "mean_n": stats.get("mean_n", float("nan")),
            "single_photon_fidelity": float(pn[1]), "p_n_after_loss": lossy_pn[:40], "homodyne": hom,
            "wigner_origin_after_loss": W0, "negative_after_loss": bool(W0 < -1e-9),
            "ideal_fock_homodyne": hom_ideal, "ideal_fock_wigner_origin_after_loss": W0_ideal,
            "ideal_fock_negative_after_loss": bool(W0_ideal < -1e-9), "eta_total": float(eta_total),
            "note": "W(0) = sum_n P(n)(1 - 2 eta)^n / pi: no Wigner negativity at the origin for eta_total <= 1/2"}
