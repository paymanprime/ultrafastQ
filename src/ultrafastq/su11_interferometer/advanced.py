# SPDX-License-Identifier: MIT
"""Advanced SU(1,1) metrology.

Built on :func:`.su11.su11_state` (squeezer – internal loss – phase –
squeezer – detection) and :func:`.fisher.gaussian_qfi`.

* :func:`seeded_su11_state` — a coherent seed ``β`` in arm 0 before the
  first squeezer (Plick, Anisimov *et al.*): the phase-sensing arm holds
  ``|β|²cosh²r + sinh²r`` photons and the QFI of its phase is four times
  their variance, ``sinh²2r + 4|β|²cosh²r·cosh2r``, which grows as
  ``|β|²e^{4r}/2`` at high gain.
* :func:`truncated_su11_state` — the second squeezer is replaced by
  balanced homodyne detection of both arms (Anderson *et al.*): the state
  after the phase shift is returned; :func:`truncated_su11_cfi` evaluates
  the classical Fisher information of the joint quadrature measurement.
* :func:`hybrid_su11_su2_state` — squeezer followed by a 50:50 beam
  splitter (SU(2) readout of a two-mode squeezed input).
* :func:`qfi_matrix` — quantum Fisher information matrix of a Gaussian
  state family in several parameters by the polarization identity on the
  single-parameter Bures QFI, ``F_ij = [Q(e_i+e_j) − Q(e_i) − Q(e_j)]/2``,
  and :func:`multiparameter_bound` for phase with the internal loss as a
  nuisance parameter (Cramér–Rao with and without knowledge of the loss).
* :func:`adaptive_bayesian_phase` — sequential Bayesian estimation of the
  phase from single-shot intensity-difference or homodyne outcomes with an
  adaptive reference phase that keeps the working point at maximum
  Fisher information; returns posterior variance versus shots against
  the non-adaptive protocol.
* :func:`su11_spectroscopy` — frequency-resolved SU(1,1) interference with
  a dispersive sample ``φ(ω) = [n(ω) − 1] ω L / c`` between the stages and
  a group-velocity mismatch inside the crystals that reduces the
  visibility; retrieves the sample phase from the fringe positions.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.stats import norm

from ..gaussian_multimode import MultimodeGaussianState
from ..gaussian_multimode.core import beamsplitter_symplectic, phase_symplectic, two_mode_squeezer_symplectic
from .fisher import gaussian_qfi


def seeded_su11_state(r1: float, phi: float, seed: complex = 0.0, unbalance: float = 1.0,
                      eta_internal: float = 1.0, eta_detection: float = 1.0) -> MultimodeGaussianState:
    """SU(1,1) interferometer with a coherent seed in arm 0."""
    st = MultimodeGaussianState.vacuum(2).displace([complex(seed), 0.0])
    st = st.apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r1))
    if eta_internal < 1.0:
        st = st.loss([eta_internal, eta_internal])
    st = st.apply_symplectic(phase_symplectic([phi, 0.0]))
    st = st.apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, -unbalance * r1))
    if eta_detection < 1.0:
        st = st.loss([eta_detection, eta_detection])
    return st


def truncated_su11_state(r1: float, phi: float, seed: complex = 0.0, eta_internal: float = 1.0,
                         eta_detection: float = 1.0) -> MultimodeGaussianState:
    """State before the (absent) second squeezer: squeezer, loss, phase,
    detection loss — to be read out by joint homodyne."""
    st = MultimodeGaussianState.vacuum(2).displace([complex(seed), 0.0])
    st = st.apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r1))
    if eta_internal < 1.0:
        st = st.loss([eta_internal, eta_internal])
    st = st.apply_symplectic(phase_symplectic([phi, 0.0]))
    if eta_detection < 1.0:
        st = st.loss([eta_detection, eta_detection])
    return st


def hybrid_su11_su2_state(r1: float, phi: float, seed: complex = 0.0, eta_internal: float = 1.0,
                          eta_detection: float = 1.0) -> MultimodeGaussianState:
    """Two-mode squeezer, phase in arm 0, then a 50:50 beam splitter."""
    st = truncated_su11_state(r1, phi, seed, eta_internal, 1.0)
    st = st.apply_symplectic(beamsplitter_symplectic(2, 0, 1, np.pi / 4))
    if eta_detection < 1.0:
        st = st.loss([eta_detection, eta_detection])
    return st


def truncated_su11_cfi(r1: float, phi: float, seed: complex = 0.0, eta_internal: float = 1.0,
                       eta_detection: float = 1.0, quadratures=(0, 3), eps: float = 1e-4) -> float:
    """Classical Fisher information of the joint homodyne readout (default
    x of arm 0 and p of arm 1) for the truncated scheme: Gaussian outcome
    distribution with parameter-dependent mean and covariance."""
    def stats(p):
        st = truncated_su11_state(r1, p, seed, eta_internal, eta_detection)
        idx = list(quadratures)
        return st.mean[idx], st.cov[np.ix_(idx, idx)]
    m0, S0 = stats(phi)
    mp, Sp = stats(phi + eps)
    mm, Sm = stats(phi - eps)
    dm = (mp - mm) / (2 * eps)
    dS = (Sp - Sm) / (2 * eps)
    Si = np.linalg.inv(S0)
    return float(dm @ Si @ dm + 0.5 * np.trace(Si @ dS @ Si @ dS))


def qfi_matrix(state_fn: Callable[..., MultimodeGaussianState], params: Sequence[float], eps: float = 1e-4) -> np.ndarray:
    """QFI matrix by the polarization identity on the single-parameter QFI
    along directions in parameter space."""
    params = np.asarray(params, float)
    k = len(params)

    def Q(direction):
        def fn(t):
            return state_fn(*(params + t * direction))
        return gaussian_qfi(fn, 0.0)
    F = np.zeros((k, k))
    Qi = [Q(np.eye(k)[i]) for i in range(k)]
    for i in range(k):
        F[i, i] = Qi[i]
        for j in range(i + 1, k):
            F[i, j] = F[j, i] = 0.5 * (Q(np.eye(k)[i] + np.eye(k)[j]) - Qi[i] - Qi[j])
    return F


def multiparameter_bound(r1: float, phi: float, eta_internal: float, seed: complex = 0.0, unbalance: float = 1.0,
                         eta_detection: float = 1.0) -> dict:
    """Phase and internal-loss QFI matrix for the (seeded) SU(1,1) and the
    Cramér–Rao bounds on the phase with the loss known versus estimated
    simultaneously (nuisance parameter)."""
    def fn(p, eta):
        return seeded_su11_state(r1, p, seed, unbalance, float(np.clip(eta, 1e-6, 1.0)), eta_detection)
    F = qfi_matrix(fn, [phi, eta_internal])
    var_known = 1.0 / F[0, 0] if F[0, 0] > 0 else float("inf")
    Finv = np.linalg.pinv(F)
    var_joint = float(Finv[0, 0])
    return {"qfi_matrix": F, "phase_variance_loss_known": float(var_known),
            "phase_variance_loss_estimated": var_joint,
            "penalty_factor": float(var_joint / var_known) if var_known > 0 else float("nan"),
            "correlation": float(F[0, 1] / np.sqrt(F[0, 0] * F[1, 1])) if F[0, 0] * F[1, 1] > 0 else float("nan")}


def _intensity_difference_stats(st: MultimodeGaussianState) -> tuple[float, float]:
    from ..gaussian_multimode.mixture import _gaussian_nn, gaussian_mode_moments
    m0, m1 = gaussian_mode_moments(st.reduced_single(0)), gaussian_mode_moments(st.reduced_single(1))
    cov01 = _gaussian_nn(st, 0, 1) - m0["mean_n"] * m1["mean_n"]
    return m0["mean_n"] - m1["mean_n"], m0["var_n"] + m1["var_n"] - 2 * cov01


def adaptive_bayesian_phase(true_phase: float, r1: float, n_shots: int = 200, readout: str = "homodyne",
                            seed: complex = 3.0, eta_internal: float = 1.0, n_grid: int = 361,
                            adaptive: bool = True, rng: Optional[np.random.Generator] = None) -> dict:
    """Sequential Bayesian phase estimation with an adjustable reference
    phase.  Single-shot outcomes are Gaussian with the mean and variance
    of the readout (homodyne x of arm 0 in the truncated scheme, or the
    intensity difference of the full SU(1,1) treated as Gaussian); the
    posterior over a phase grid is updated shot by shot and, if adaptive,
    the reference phase is set so that the current estimate sits at the
    working point of maximum Fisher information; the non-adaptive baseline
    alternates two fixed references (working point and working point + π/2,
    "phase diversity") to break the φ ↔ −φ ambiguity of a single setting."""
    rng = np.random.default_rng(0) if rng is None else rng
    grid = np.linspace(-np.pi, np.pi, int(n_grid))

    def readout_stats(total_phase):
        if readout == "homodyne":
            st = truncated_su11_state(r1, total_phase, seed, eta_internal)
            return float(st.mean[0]), float(st.cov[0, 0])
        st = seeded_su11_state(r1, total_phase, seed, 1.0, eta_internal)
        return _intensity_difference_stats(st)

    # working point: phase of maximum single-shot Fisher information
    probe = np.linspace(-np.pi, np.pi, 73)
    fis = []
    for p in probe:
        mp, vp = readout_stats(p + 1e-4)
        mm, vm = readout_stats(p - 1e-4)
        m0, v0 = readout_stats(p)
        dm = (mp - mm) / 2e-4
        dv = (vp - vm) / 2e-4
        fis.append(dm**2 / v0 + 0.5 * (dv / v0) ** 2)
    phi_star = float(probe[int(np.argmax(fis))])
    log_post = np.zeros_like(grid)
    means = np.array([readout_stats(g)[0] for g in grid])
    vars_ = np.array([readout_stats(g)[1] for g in grid])
    est_path, var_path = [], []
    ref = phi_star            # non-adaptive: alternate two references (working point, +π/2) to break the φ ↔ −φ ambiguity
    for k in range(int(n_shots)):
        total = true_phase + ref
        m, v = readout_stats(total)
        x = rng.normal(m, np.sqrt(v))
        # likelihood over the grid for candidate true phases g: outcome stats at g + ref
        shifted = np.interp(((grid + ref + np.pi) % (2 * np.pi)) - np.pi, grid, means)
        shifted_v = np.interp(((grid + ref + np.pi) % (2 * np.pi)) - np.pi, grid, vars_)
        log_post += norm.logpdf(x, shifted, np.sqrt(shifted_v))
        log_post -= log_post.max()
        post = np.exp(log_post)
        post /= post.sum()
        c = np.sum(post * np.cos(grid))
        s_ = np.sum(post * np.sin(grid))
        est = float(np.arctan2(s_, c))
        circ_var = float(1.0 - np.hypot(c, s_))
        est_path.append(est)
        var_path.append(circ_var)
        if adaptive:
            ref = phi_star - est
        else:
            ref = phi_star + (0.5 * np.pi if (k % 2) else 0.0)
    return {"estimate": est_path[-1], "true_phase": float(true_phase), "posterior_circular_variance": np.array(var_path),
            "estimate_path": np.array(est_path), "working_point": phi_star, "adaptive": bool(adaptive),
            "final_error": float(np.angle(np.exp(1j * (est_path[-1] - true_phase))))}


def su11_spectroscopy(omega: np.ndarray, r1: float, sample_index_fn: Callable[[np.ndarray], np.ndarray],
                      sample_length: float, crystal_gvm_phase: float = 0.0, seed: complex = 0.0,
                      eta_internal: float = 1.0, noise_photons: float = 0.0,
                      rng: Optional[np.random.Generator] = None) -> dict:
    """Frequency-resolved SU(1,1) interference with a dispersive sample
    between the stages: at each ω the phase is φ(ω) = [n(ω) − 1] ω L / c
    (c = 1 in the frequency units chosen), plus a quadratic crystal
    group-velocity-mismatch phase ``crystal_gvm_phase·(ω − ω₀)²`` that is
    not compensated between the stages; the output photon number of arm 0
    is computed with :func:`seeded_su11_state`, shot noise is added if
    requested, and the sample phase is retrieved from the fringes."""
    rng = np.random.default_rng(0) if rng is None else rng
    omega = np.asarray(omega, float)
    w0 = float(np.mean(omega))
    phase = (sample_index_fn(omega) - 1.0) * omega * sample_length + crystal_gvm_phase * (omega - w0) ** 2
    from ..gaussian_multimode.mixture import gaussian_mode_moments
    n_out = np.array([gaussian_mode_moments(seeded_su11_state(r1, p, seed, 1.0, eta_internal).reduced_single(0))["mean_n"] for p in phase])
    n_ref = np.array([gaussian_mode_moments(seeded_su11_state(r1, p, seed, 1.0, eta_internal).reduced_single(0))["mean_n"] for p in (0.0, np.pi)])
    n_min, n_max = min(n_ref), max(n_ref)
    visibility = float((n_max - n_min) / (n_max + n_min)) if n_max + n_min > 0 else float("nan")
    signal = n_out + (rng.normal(0, np.sqrt(np.maximum(n_out, 1e-12) + noise_photons), size=n_out.shape) if noise_photons >= 0 and rng is not None and noise_photons > 0 else 0.0)
    # calibrate the fringe n(φ) = a + R cos(φ − φ0) on a reference scan, then invert
    cal_phi = np.linspace(0, 2 * np.pi, 25, endpoint=False)
    cal_n = np.array([gaussian_mode_moments(seeded_su11_state(r1, p, seed, 1.0, eta_internal).reduced_single(0))["mean_n"] for p in cal_phi])
    A = np.column_stack([np.ones_like(cal_phi), np.cos(cal_phi), np.sin(cal_phi)])
    a, b, c = np.linalg.lstsq(A, cal_n, rcond=None)[0]
    R, phi0 = float(np.hypot(b, c)), float(np.arctan2(c, b))
    cosphi = np.clip((signal - a) / R, -1, 1) if R > 0 else np.zeros_like(signal)
    truth = np.cos(phase - phi0)
    return {"omega": omega, "phase": phase, "signal": signal, "n_out": n_out, "visibility": visibility,
            "fringe": {"offset": float(a), "amplitude": R, "phase_offset": phi0},
            "retrieved_cos_phase": cosphi, "true_cos_phase": truth,
            "retrieval_rms_error": float(np.sqrt(np.mean((cosphi - truth) ** 2)))}
