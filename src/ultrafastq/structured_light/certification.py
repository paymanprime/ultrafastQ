# SPDX-License-Identifier: MIT
"""High-dimensional OAM entanglement certification and structured-light protocols (S5.6): dimension witnesses from a
coincidence matrix, the CGLMP Bell value of a two-photon amplitude, the self-torque of high harmonics driven by two
time-delayed vortices, synthetic (locally) chiral fields, and the angular Fisher information of an OAM superposition."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .chirality import degree_of_chirality
from .local_chirality import _ELLIPTICITY_MAX_CHIRALITY, _h5, _synthetic_field_vectors


def schmidt_number_from_amplitude(amplitude: np.ndarray) -> float:
    s = np.linalg.svd(np.asarray(amplitude, complex), compute_uv=False)
    w = s**2 / np.sum(s**2)
    return float(1.0 / np.sum(w**2))


def certified_dimension(coincidences: np.ndarray, *, d: Optional[int] = None,
                        fourier_coincidences: Optional[np.ndarray] = None) -> dict:
    """Schmidt-number witness from coincidences in two mutually unbiased bases (Bavaresco et al., Nat. Phys. 14, 1032
    (2018)).  A state of Schmidt number k has a fidelity F ≤ k/d with the maximally entangled state
    |Φ_d⟩ = Σ_l |l, l⟩/√d, so F > k/d certifies a Schmidt number of at least k + 1.  F is bounded from below by

        F ≥ Σ_j P̃(j, j) − (1/d) Σ_{k=1}^{d−1} [Σ_l √P(l + k mod d, l)]²,

    with P the normalized ``coincidences`` in the computational (OAM) basis, ordered so that the target correlations lie
    on the diagonal (for pairs with ℓ_s + ℓ_i = 0, list the idler modes as −ℓ), and P̃ the normalized
    ``fourier_coincidences``: rows j for the signal projected on |j̃⟩ = Σ_m e^{2πijm/d}|m⟩/√d, columns j' for the idler
    on |j̃'*⟩ = Σ_m e^{−2πij'm/d}|m⟩/√d.  The bound holds for every state (the coherences ⟨ab|ρ|a'b'⟩ it drops are
    bounded by √(P(a,b)P(a',b'))), is 1 for |Φ_d⟩ and 1/d for the separable mixture Σ_l |l,l⟩⟨l,l|/d.

    Computational-basis coincidences alone certify nothing: the separable mixture Σ_{m,n} P(m,n)|m,n⟩⟨m,n| reproduces
    any of them. Without ``fourier_coincidences`` the witness therefore returns a Schmidt number of 1, the bound F ≥
    (1/d)[2 Σ_l P(l,l) − (Σ_l √P(l,l))²] (never above 1/d) and ``certifiable`` False."""
    C = np.asarray(coincidences, float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or C.sum() <= 0 or np.any(C < 0):
        raise ValueError("coincidences must be a square, non-negative matrix with a positive sum")
    if d is not None and int(d) != C.shape[0]:
        raise ValueError(f"d = {d} differs from the {C.shape[0]} x {C.shape[0]} coincidence matrix")
    P = C / C.sum()
    d = P.shape[0]
    diag = float(np.trace(P))
    out = {"d": d, "diagonal_share": diag}
    if fourier_coincidences is None:
        F_lower = max(0.0, (2.0 * diag - float(np.sum(np.sqrt(np.diag(P)))) ** 2) / d)
        out.update({"fidelity_lower_bound": F_lower, "certified_schmidt_number": 1, "certifiable": False,
                    "note": "computational-basis coincidences alone admit a separable mixture; give the coincidences "
                            "in the Fourier bases (fourier_coincidences) to certify a Schmidt number"})
        return out
    Q = np.asarray(fourier_coincidences, float)
    if Q.shape != P.shape or Q.sum() <= 0 or np.any(Q < 0):
        raise ValueError("fourier_coincidences must be a non-negative matrix of the coincidences' shape with a positive sum")
    Q = Q / Q.sum()
    root = np.sqrt(P)
    cross = sum(float(np.sum(root[(np.arange(d) + k) % d, np.arange(d)])) ** 2 for k in range(1, d))
    F_lower = float(np.trace(Q)) - cross / d
    k = int(np.ceil(d * F_lower - 1e-9))
    out.update({"fidelity_lower_bound": float(F_lower), "certified_schmidt_number": max(k, 1), "certifiable": True,
                "fourier_diagonal_share": float(np.trace(Q))})
    return out


def cglmp_value(amplitude: np.ndarray) -> dict:
    """The Collins–Gisin–Linden–Massar–Popescu Bell value I_d of a two-photon amplitude in the d-dimensional OAM basis
    with the standard (optimal-for-the-maximally-entangled-state) measurement settings: I_d ≤ 2 classically;
    I_2 = 2√2 for the Bell state, I_3 = 2.8729 for the maximally entangled qutrit pair.

    ``amplitude[j, k]`` multiplies |j⟩_s|k⟩_i, with the modes ordered so that the correlations lie on the diagonal,
    Σ_j c_j |j⟩|j⟩, as for :func:`certified_dimension`: the settings are fixed for that form.  An OAM pair conserves
    ℓ_s + ℓ_i, so the amplitude of :func:`~ultrafastq.structured_light.oam_pair_state` on its two ascending grids lies
    on the anti-diagonal; list the idler modes in descending order (``amplitude[:, ::-1]``, or each signal value with
    its partner) before the call.  An entangled amplitude in another ordering gives a value up to zero with these
    settings: ``diagonal_share`` is the weight Σ_j |A_jj|² on the diagonal, and a share below one half is warned
    about."""
    A = np.asarray(amplitude, complex)
    A = A / np.linalg.norm(A)
    d = A.shape[0]
    if A.shape[1] != d:
        raise ValueError("a square d x d amplitude in the OAM basis is needed")
    diagonal_share = float(np.sum(np.abs(np.diag(A)) ** 2))
    if diagonal_share < 0.5:
        import warnings
        warnings.warn(f"cglmp_value: {100 * diagonal_share:.0f} % of the weight of the amplitude lies on its diagonal; the settings "
                      "assume the correlations there (for an OAM pair with l_s + l_i fixed, list the idler modes in descending "
                      "order), and the value returned is not a bound on the state's nonlocality", stacklevel=2)
    alphas = [0.0, 0.5]
    betas = [0.25, -0.25]
    j = np.arange(d)

    def alice_basis(alpha):
        # |k>_{A,a} = (1/sqrt d) sum_j exp(i 2 pi j (k + alpha) / d) |j>
        return np.array([np.exp(2j * np.pi * j * (k + alpha) / d) / np.sqrt(d) for k in range(d)])

    def bob_basis(beta):
        # |l>_{B,b} = (1/sqrt d) sum_j exp(i 2 pi j (-l + beta) / d) |j>
        return np.array([np.exp(2j * np.pi * j * (-el + beta) / d) / np.sqrt(d) for el in range(d)])

    def joint_prob(alpha, beta):
        Ba, Bb = alice_basis(alpha), bob_basis(beta)
        P = np.zeros((d, d))
        for ka in range(d):
            for kb in range(d):
                P[ka, kb] = abs(np.conj(Ba[ka]) @ A @ np.conj(Bb[kb])) ** 2
        return P / P.sum()

    def prob_diff(P, k):
        # P(A_a = B_b + k mod d)
        return float(sum(P[(kb + k) % d, kb] for kb in range(d)))

    I = 0.0
    for k in range(d // 2):
        coef = 1.0 - 2.0 * k / (d - 1)
        P00 = joint_prob(alphas[0], betas[0])
        P01 = joint_prob(alphas[0], betas[1])
        P10 = joint_prob(alphas[1], betas[0])
        P11 = joint_prob(alphas[1], betas[1])
        term = (prob_diff(P00, k) + prob_diff(P10, -k - 1) + prob_diff(P11, k) + prob_diff(P01, -k)
                - prob_diff(P00, -k - 1) - prob_diff(P10, k) - prob_diff(P11, -k - 1) - prob_diff(P01, k + 1))
        I += coef * term
    return {"I_d": float(I), "d": d, "classical_bound": 2.0, "violates": bool(I > 2.0 + 1e-9), "diagonal_share": diagonal_share}


def self_torque(q: int, l1: int, l2: int, delay: float, *, duration: float = 1.0, t: Optional[np.ndarray] = None) -> dict:
    """Time-dependent OAM of harmonic q driven by two time-delayed vortices of charges l1, l2 (Rego et al., Science 364,
    eaaw9486 (2019), Eq. 2 with the instantaneous amplitudes):

        ℓ_q(t) = q [(1 − η) ℓ₁ + η ℓ₂],    η(t) = U₂(t) / [U₁(t) + U₂(t)],

    η the relative field amplitude of the second driver.  The pulses are Gaussian and of equal duration, with the
    intensities I_j(t) = exp(−((t ± t_d/2)/τ)²) (the first pulse leads; τ = ``duration``, the 1/e half-width of the
    intensity; t_d = ``delay``) and the amplitudes U_j = √I_j.  The amplitudes weigh the two charges because the
    harmonic field is a power of the driving field: the OAM comb of (U₁e^{iℓ₁φ} + U₂e^{iℓ₂φ})^q
    (:func:`~ultrafastq.structured_light.harmonic_oam_spectrum`) has this mean to within 0.3 |ℓ₂ − ℓ₁|, and 2q/(2q − 1)
    times its slope at the crossing.  ``self_torque`` is that slope, dℓ_q/dt at t = 0, equal to q (ℓ₂ − ℓ₁) t_d/(4τ²):
    (ln 2) q (ℓ₂ − ℓ₁)/t_d at a delay equal to the intensity FWHM 2√(ln 2) τ, the estimate ξ ≈ q (ℓ₂ − ℓ₁)/t_d of the
    reference up to the factor of the envelope.  ``oam_early`` and ``oam_late`` are the values at the ends of the time
    grid (by default ±(2τ + t_d)); they tend to q ℓ₁ and q ℓ₂ as e^{−|t| t_d/τ²}.  A single driver conserves
    ℓ_q = q ℓ."""
    t = np.linspace(-2 * duration - delay, 2 * duration + delay, 2001) if t is None else np.asarray(t, float)
    from scipy.special import expit
    eta = expit(t * float(delay) / float(duration) ** 2)          # U₂/(U₁ + U₂): U₁/U₂ = e^{−t t_d/τ²} for these envelopes
    lq = int(q) * (int(l1) + (int(l2) - int(l1)) * eta)
    slope = np.gradient(lq, t)
    k0 = int(np.argmin(np.abs(t)))
    return {"t": t, "oam": lq, "self_torque": float(slope[k0]), "oam_early": float(lq[0]), "oam_late": float(lq[-1]),
            "conserved_single_driver": bool(l1 == l2)}


def synthetic_chiral_field(omega: float, e1: float, e2: float, phase: float, *,
                           ellipticity: float = _ELLIPTICITY_MAX_CHIRALITY, t: Optional[np.ndarray] = None) -> dict:
    """The locally chiral ω–2ω model field of Ayuso et al. (Nat. Photon. 13, 866 (2019)),

        F(t) = e1 cos ωt x̂ + ε e1 sin ωt ŷ + e2 cos(2ωt + φ) ẑ:

    an elliptical ω component in the xy plane and a 2ω component out of it.  Its chirality is their chiral correlation
    function, the complex pseudoscalar ``chiral_correlation``

        h⁽⁵⁾ = {F*(2ω)·[F*(ω) × F(ω)]}[F(ω)·F(ω)] = 2iε(1 − ε²)e1⁴e2 e^{iφ}

    (in the library's convention F(t) = Re Σ_m F_m e^{−imωt}), non-zero at every two-colour phase when 0 < |ε| < 1 and
    e2 ≠ 0: φ turns the phase of h, not its size.  ``handedness`` is σ_L = sign(ε(1 − ε²)e2) in h = iσ_L|h|e^{iφ}: the mirror
    image at the same φ (ε → −ε, the reflection y → −y) carries −σ_L and −h, and shifting φ by π gives −h as well
    (the other enantiomer).  ``fourier_components`` lists (m, F_m) for ``symmetry.dynamical_symmetry_group``, which
    finds no improper operation in the field; ε = 0 (a planar field), ε = ±1 (a circular ω) or e2 = 0 is achiral, with
    h = 0 and σ_L = 0.  The default ε = 1/√3 maximizes |h| at a fixed e1.  ``transverse_degree_of_chirality`` is the
    optical chirality of the ω component's Jones vector (1, iε)."""
    t = np.linspace(0.0, 2 * np.pi / omega, 1001) if t is None else np.asarray(t, float)
    eps = float(ellipticity)
    Ex = float(e1) * np.cos(omega * t)
    Ey = eps * float(e1) * np.sin(omega * t)
    Ez = float(e2) * np.cos(2 * omega * t + float(phase))
    f1, f2 = _synthetic_field_vectors(e1, e2, phase, eps)
    h = _h5(f1, f2)
    sigma = int(np.sign(eps * (1.0 - eps**2) * float(e2))) if float(e1) != 0.0 else 0
    E = np.stack([Ex, Ey, Ez], axis=1)
    return {"t": t, "field": E, "chiral_correlation": h, "handedness": sigma, "ellipticity": eps,
            "fourier_components": [(1, f1), (2, f2)],
            "transverse_degree_of_chirality": float(degree_of_chirality(np.array([1.0, 1j * eps]), omega))}


def enantiosensitive_signal(response_import, field: dict) -> dict:
    """The dissymmetry g = 2 (S_L − S_R) / (S_L + S_R) of an imported molecular response evaluated on a synthetic
    chiral field and on its mirror image, whose chiral correlation is −h (the response is an import: a callable of the
    field's chiral correlation h returning a real signal, e.g. the intensity |a + c h|² of interfering achiral and
    chiral amplitudes; excluded from quantitative checks).  h is the complex h⁽⁵⁾ of
    :func:`synthetic_chiral_field`, and a response that returns a complex value is refused."""
    h = field["chiral_correlation"]
    sL, sR = response_import(h), response_import(-h)
    for s_ in (sL, sR):
        if abs(np.imag(s_)) > 1e-12 * max(1.0, abs(np.real(s_))):
            raise ValueError("the response must return a real signal of the complex chiral correlation h, "
                             "such as an intensity |a + c h|^2")
    sL, sR = float(np.real(sL)), float(np.real(sR))
    g = 2.0 * (sL - sR) / max(sL + sR, 1e-300)
    return {"signal_left": sL, "signal_right": sR, "dissymmetry": g}


def angular_fisher_information(l: int, n_photons: int = 1) -> dict:
    """Fisher information about a rotation θ carried by the superposition (|ℓ⟩ + |−ℓ⟩)/√2: the fringe cos²(ℓθ) gives
    F = 4 ℓ² per photon (the OAM analogue of the N00N phase sensitivity)."""
    return {"fisher": 4.0 * int(l) ** 2 * int(n_photons), "cramer_rao_bound": 1.0 / np.sqrt(4.0 * int(l) ** 2 * int(n_photons))}


__all__ = ["schmidt_number_from_amplitude", "certified_dimension", "cglmp_value", "self_torque", "synthetic_chiral_field",
           "enantiosensitive_signal", "angular_fisher_information"]
