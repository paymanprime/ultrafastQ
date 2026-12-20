# SPDX-License-Identifier: MIT
"""Spiral bandwidth and the angular/OAM Schmidt structure of down-conversion: one kernel builder on the ``oam`` carrier,
decomposed by the mode algebra's Schmidt routine — the link between ``bsv_source`` and ``structured_light``."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..modes import Mode, SchmidtResult, schmidt


def angular_kernel(l_max: int, *, pump_waist: float = 1.0, phase_matching_width: float = 1.0, l_pump: int = 0) -> tuple:
    """Two-photon OAM amplitude C(l_s, l_i) of a Gaussian pump of waist w_p through a thin crystal, in a Gaussian
    model: on the ridge l_s + l_i = l_pump that the conservation of OAM fixes, a Gaussian in the OAM difference whose
    width grows with ``pump_waist``.  The spiral bandwidth of down-conversion depends on the pump waist and on the
    crystal length (Torres, Alexandrescu and Torner, Phys. Rev. A 68, 050301 (2003)); for a thin crystal and Gaussian
    collection modes of waist w_s the amplitude is geometric in |l|, [2γ²/(1 + 2γ²)]^{|l|} with γ = w_p/w_s (Miatto,
    Yao and Barnett, Phys. Rev. A 83, 033816 (2011), arXiv:1011.5970, Eq. 26).  The Gaussian here stands for that
    spectrum with one width parameter; it is not its closed form.

    ``phase_matching_width`` weighs the OAM sum, l_s + l_i − l_pump, which the conservation fixes at zero: on the ridge
    its Gaussian is one, so the width leaves the kernel unchanged and the spiral bandwidth of this model is set by
    ``pump_waist`` alone."""
    ls = np.arange(-int(l_max), int(l_max) + 1)
    L_s, L_i = np.meshgrid(ls, ls, indexing="ij")
    conserve = (L_s + L_i == int(l_pump)).astype(float)
    kernel = conserve * np.exp(-((L_s - L_i) ** 2) / (2.0 * (2.0 * float(pump_waist)) ** 2)) \
        * np.exp(-((L_s + L_i - int(l_pump)) ** 2) / (2.0 * float(phase_matching_width) ** 2))
    return ls, kernel / np.linalg.norm(kernel)


def spiral_bandwidth(l_max: int, *, pump_waist: float = 1.0, phase_matching_width: float = 1.0, l_pump: int = 0) -> dict:
    """The spiral spectrum P(l) = Σ_i |C(l, l_pump − l)|² and its Schmidt number K = 1/Σ P(l)²: the OAM entanglement
    dimensionality of the pair."""
    ls, C = angular_kernel(l_max, pump_waist=pump_waist, phase_matching_width=phase_matching_width, l_pump=l_pump)
    P = np.sum(np.abs(C) ** 2, axis=1)
    P = P / P.sum()
    return {"l": ls, "spectrum": P, "schmidt_number": float(1.0 / np.sum(P**2)), "l_pump": int(l_pump)}


def oam_schmidt(l_max: int, n_modes: Optional[int] = None, **kw) -> SchmidtResult:
    """Schmidt decomposition of the angular kernel on the ``oam`` carrier: the weights and K of the mode algebra's
    routine (the same as on every other carrier), with the modes in the OAM basis, each labelled by its own l.

    The kernel lives on the ridge l_s + l_i = l_pump, so every Schmidt mode is one OAM value, and the weights come in
    equal pairs (l_s and l_pump − l_s), within which an SVD may return any mixture: the modes are therefore the OAM
    states themselves, in the order of the weights (and of l within a pair)."""
    ls, C = angular_kernel(l_max, **kw)
    res = schmidt(C, "oam", convention="amplitude")
    n = ls.size
    rows, cols = np.nonzero(C)
    lam = np.abs(C[rows, cols]) ** 2
    lam = lam / lam.sum()
    # the two members of a pair have bit-equal weights (the kernel's (l_s − l_i)² is the same), so a pair sorts by l
    order = sorted(range(rows.size), key=lambda j: (-float(lam[j]), int(ls[rows[j]])))
    if not np.allclose(lam[order], res.weights[:rows.size], rtol=0.0, atol=1e-12):
        raise RuntimeError("oam_schmidt: the ridge weights differ from the SVD's")       # the kernel is not a ridge
    left, right = np.zeros((n, n), complex), np.zeros((n, n), complex)
    pairs = [(int(rows[j]), int(cols[j])) for j in order]
    # the grid's values off the ridge (l_pump ≠ 0 puts some partners outside ±l_max) carry no weight
    pairs += list(zip(sorted(set(range(n)) - set(rows.tolist())), sorted(set(range(n)) - set(cols.tolist()))))
    for k, (r, c) in enumerate(pairs):
        left[r, k] = 1.0
        right[c, k] = np.conj(C[r, c]) / abs(C[r, c]) if C[r, c] != 0 else 1.0
    if np.isrealobj(C):
        left, right = left.real, right.real
    m = n if n_modes is None else int(n_modes)
    labels = [int(ls[r]) for r, _ in pairs][:m]
    w = np.concatenate([lam[order], np.zeros(n - rows.size)])[:m]          # the weights of these columns, exactly
    spec = tuple(Mode("oam", labels[k], basis="schmidt", meta={"weight": float(w[k])}) for k in range(len(labels)))
    return SchmidtResult(w, left[:, :m], right[:, :m], float(res.K), "amplitude", "oam", spec)


def high_gain_angular_schmidt(gain: float, l_max: int, **kw) -> dict:
    """Angular Schmidt structure of high-gain PDC: the low-gain weights λ_k become sinh²(g√λ_k) mode populations, and
    the effective mode number K(g) = (Σ n_k)²/Σ n_k² drops with gain (Sharapova 2015; Beltran 2017)."""
    res = oam_schmidt(l_max, **kw)
    n = np.sinh(float(gain) * np.sqrt(res.weights)) ** 2
    K_eff = float(n.sum() ** 2 / np.sum(n**2)) if n.sum() > 0 else float("nan")
    return {"low_gain_schmidt_number": float(res.K), "effective_mode_number": K_eff, "populations": n, "gain": float(gain)}


def stokes_covariance(state) -> dict:
    """Stokes-operator means and covariance of a two-mode (polarization) Gaussian state on the ``polarization``
    carrier (Korolkova 2002): S_1 = n_x - n_y, S_2 = a_x† a_y + h.c., S_3 = -i(a_x† a_y - h.c.), S_0 = n_x + n_y,
    from the photon-number covariance machinery of the Gaussian core; polarization squeezing is Var(S_k) below
    |<S_0>| for some k.  The signs are those of :func:`~ultrafastq.structured_light.vector_beam_stokes`:
    <S_3> = +|α|² for the coherent state with α_y = i α_x."""
    from ..gaussian_multimode import MultimodeGaussianState
    from ..gaussian_multimode.harmonics import intensity_covariance
    from ..modes import basis_change
    st = state if isinstance(state, MultimodeGaussianState) else MultimodeGaussianState(state.mean, state.cov)
    if st.n_modes != 2:
        raise ValueError("Stokes operators need a two-mode (x, y) state")
    n = st.mean_photon_numbers()
    C = np.asarray(intensity_covariance(st))
    # S_2 and S_3 are number differences in the rotated bases: b = (a_x ± a_y)/√2 gives a_x†a_y + h.c., and
    # b = (a_x ∓ i a_y)/√2 gives −i(a_x†a_y − h.c.) = 2 Im a_x†a_y, positive for a_y = i a_x
    U2 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    U3 = np.array([[1, -1j], [1, 1j]]) / np.sqrt(2)
    out = {"S0_mean": float(n.sum()), "S1_mean": float(n[0] - n[1]), "S1_var": float(C[0, 0] + C[1, 1] - 2 * C[0, 1])}
    for k, U in ((2, U2), (3, U3)):
        rot = basis_change(st, U, f"stokes{k}")
        nr = rot.mean_photon_numbers()
        Cr = np.asarray(intensity_covariance(rot))
        out[f"S{k}_mean"] = float(nr[0] - nr[1])
        out[f"S{k}_var"] = float(Cr[0, 0] + Cr[1, 1] - 2 * Cr[0, 1])
    out["polarization_squeezed"] = bool(any(out[f"S{k}_var"] < abs(out["S0_mean"]) - 1e-12 for k in (1, 2, 3)))
    return out


__all__ = ["angular_kernel", "spiral_bandwidth", "oam_schmidt", "high_gain_angular_schmidt", "stokes_covariance"]
