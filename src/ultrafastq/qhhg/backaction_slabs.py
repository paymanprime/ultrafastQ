# SPDX-License-Identifier: MIT
"""Medium back-action slab by slab, the density-length map of the fixed driver, and the fidelity of the conditioned
driver to the ideal cat.

**Slabs** (:func:`slab_shot`).  A shot of n_0 driver photons at peak intensity I_0 crosses a gas jet cut into
``n_slabs`` slabs of N_s atoms each.  The mode area and the pulse are kept fixed, so the intensity follows the photon
number, I = I_0 n / n_0.  In slab j the shot ionizes k_ion,j = N_s eta(I_j) atoms (mean given the shot), each taking
m_ion = (I_p + 2 U_p(I_j))/omega driver photons (the drift energy, as in ``backaction_mixture``), and the harmonic
field grows by the slab's coherent contribution,

    A_j = A_{j-1} + N_s a(I_j) exp(i dk z_j),    H_j = |A_j|^2,

with a the single-atom amplitude (|a|^2 photons per atom) and dk the phase mismatch.  The slab pays q (H_j - H_{j-1})
driver photons, fewer than nothing when a mismatched slab converts harmonic photons back.  A slab that would take more
than a tenth of the driver is halved (explicit steps along the jet, refined where the driver changes fast).  The
bookkeeping is exact:

    n_{j+1} = n_j - m_ion(I_j) k_ion,j - q (H_j - H_{j-1}),     n_0 - n_out = sum_j m_ion(I_j) k_ion,j + q H_out.

With one slab it is the model of ``joint_driver_harmonic_mixture`` (all atoms at the entrance intensity); more slabs
add the feedback of the depleted driver on the medium, which lowers the depletion of a strongly depleted shot (its
later atoms see a weaker field).  The shot average over the driver's intensity law is a quadrature
(:func:`slab_depletion`, the nodes of ``joint_driver_harmonic_mixture``).

**The density-length map** (:func:`fixed_driver_map`): the mean depletion fraction (photons lost over photons in) over
gas density and jet length, with the verdict of ``fixed_driver_validity`` (valid below 1 %, marginal below 10 %),
and per density the length where the fixed driver stops being valid.

**Cat fidelity** (:func:`cat_fidelity`): F = <cat|rho_c|cat> of the conditioned driver, the mixture of the shots'
kittens |alpha_k + d_k> - <alpha_k|alpha_k + d_k>|alpha_k> (``qed.conditioning.conditioned_cat``) with the weights
w_k P(click|k), to the ideal kitten of a reference shot, from the overlaps of coherent states in closed form.  The
norm of a kitten is 1 - exp(-|d|^2).  In the fixed frame the kittens sit at their shots' amplitudes and the fidelity
falls as the overlaps exp(-|alpha_k - alpha_ref|^2): a bright fluctuating driver leaves none; in the shot-locked frame
(each kitten referred to its own shot) only the spread of the shifts d_k remains.  Independent check: F equals
2 pi int W_cat W_rho dx dp of the Wigner functions (``qed.conditioned_mixtures``).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["mode_area_cm2", "slab_shot", "slab_depletion", "fixed_driver_map", "cat_fidelity", "LOSCHMIDT_CM3_PER_MBAR"]

_AU_I = 3.50944758e16
_HARTREE_J = 4.3597447222071e-18
#: number density of an ideal gas per mbar at 293.15 K (cm^-3)
LOSCHMIDT_CM3_PER_MBAR = 100.0 / (1.380649e-23 * 293.15) * 1e-6


def mode_area_cm2(mean_photons: float, mean_intensity_wcm2: float, omega: float, tau_eff_s: float) -> float:
    """The mode area A with n hbar omega = I A tau_eff (tau_eff: the pulse's effective duration, int I dt / I_peak)."""
    return float(mean_photons) * float(omega) * _HARTREE_J / (float(mean_intensity_wcm2) * float(tau_eff_s))


def slab_shot(I0_wcm2: float, n0: float, *, ionization_fn: Callable, amplitude_fn: Callable, q: int, Ip: float, omega: float,
              n_atoms: float, n_slabs: int = 64, length_mm: float = 1.0, phase_mismatch_per_mm: float = 0.0, refine: bool = True) -> dict:
    """One shot through the slabs (module docstring): ``ionization_fn(I)`` the ionization probability per atom of a
    shot at peak intensity I (W/cm^2), ``amplitude_fn(I)`` the single-atom harmonic amplitude (|a|^2 photons per
    atom), ``n_atoms`` the atoms in the mode over the whole jet.  ``refine`` False keeps the slabs as given (one slab:
    every atom at the entrance intensity, the model of ``joint_driver_harmonic_mixture``).  Returns the outgoing photon
    number, its parts, the depletion fraction and the intensity entering every slab."""
    n_slabs = int(n_slabs)
    dz0 = float(length_mm) / n_slabs
    rho = float(n_atoms) / float(length_mm)                          # atoms per mm in the mode
    state = {"n": float(n0), "A": 0.0 + 0.0j, "H": 0.0, "ion": 0.0, "steps": 0}

    def step(z0: float, dz: float, depth: int = 0) -> None:
        """One slab [z0, z0 + dz] at its entrance intensity; halved while it would take more than a tenth of the driver
        (explicit steps along z, refined where the driver changes fast)."""
        n = state["n"]
        I = float(I0_wcm2) * max(n, 0.0) / float(n0)
        if I <= 0.0:
            return
        Ns = rho * dz
        up = I / _AU_I / (4 * omega**2)
        paid_ion = (Ip + 2 * up) / omega * Ns * float(np.asarray(ionization_fn(I)).reshape(-1)[0])
        A_new = state["A"] + Ns * complex(np.asarray(amplitude_fn(I)).reshape(-1)[0]) * np.exp(1j * float(phase_mismatch_per_mm) * (z0 + 0.5 * dz))
        H_new = abs(A_new) ** 2
        loss = paid_ion + int(q) * (H_new - state["H"])
        if refine and loss > 0.1 * n and depth < 30:
            step(z0, 0.5 * dz, depth + 1)
            step(z0 + 0.5 * dz, 0.5 * dz, depth + 1)
            return
        state["n"] = n - loss
        state["A"], state["H"] = A_new, H_new
        state["ion"] += paid_ion
        state["steps"] += 1
    I_in = np.empty(n_slabs)
    for j in range(n_slabs):
        I_in[j] = float(I0_wcm2) * max(state["n"], 0.0) / float(n0)
        step(j * dz0, dz0)
    n = state["n"]
    return {"n_out": n, "n_in": float(n0), "lost_to_ionization": state["ion"], "harmonic_photons": state["H"],
            "lost_to_harmonics": int(q) * state["H"], "depletion_fraction": (float(n0) - n) / float(n0), "intensity_in_slabs": I_in,
            "steps": state["steps"]}


def _law_nodes(n_modes: float, n_nodes: int, tail: float) -> tuple:
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(1.0, float(n_modes))
    qq = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    p = np.concatenate([np.linspace(1e-9, 0.5, int(n_nodes) // 2, endpoint=False), (1 - qq)[::-1]])
    w = np.gradient(p)
    return law.ppf(p), w / w.sum()


def slab_depletion(mean_intensity_wcm2: float, *, mean_photons: float, ionization_fn: Callable, amplitude_fn: Callable, q: int, Ip: float,
                   omega: float, n_atoms: float, n_modes: float = 1.0, coherent: bool = False, n_slabs: int = 64, length_mm: float = 1.0,
                   phase_mismatch_per_mm: float = 0.0, n_nodes: int = 256, tail: float = 1e-7) -> dict:
    """The mean depletion of the driver over its intensity law (``coherent``: one shot at the mean), with the slabs and
    with one slab (the entrance intensity for all atoms): the photon-weighted depletion fraction (photons lost over
    photons in), the mean outgoing photon number, the mean harmonic photons and the ionized atoms."""
    u, w = (np.ones(1), np.ones(1)) if coherent else _law_nodes(n_modes, n_nodes, tail)
    kw = dict(ionization_fn=ionization_fn, amplitude_fn=amplitude_fn, q=q, Ip=Ip, omega=omega, n_atoms=n_atoms, length_mm=length_mm,
              phase_mismatch_per_mm=phase_mismatch_per_mm)
    rows = [slab_shot(float(mean_intensity_wcm2) * x, float(mean_photons) * x, n_slabs=n_slabs, **kw) for x in u]
    one = [slab_shot(float(mean_intensity_wcm2) * x, float(mean_photons) * x, n_slabs=1, refine=False, **kw) for x in u]
    n_in = float(mean_photons) * u

    def frac(rr):
        return float(w @ (n_in - np.array([r["n_out"] for r in rr]))) / float(w @ n_in)
    return {"depletion_fraction": frac(rows), "depletion_fraction_one_slab": frac(one),
            "mean_out": float(w @ np.array([r["n_out"] for r in rows])),
            "mean_harmonic_photons": float(w @ np.array([r["harmonic_photons"] for r in rows])),
            "mean_ionized_atoms_photons": float(w @ np.array([r["lost_to_ionization"] for r in rows])),
            "shot_depletion": np.array([r["depletion_fraction"] for r in rows]), "u": u, "weights": w,
            "n_slabs": int(n_slabs), "coherent": bool(coherent), "n_modes": float(n_modes)}


def fixed_driver_map(pressures_mbar: Sequence[float], lengths_mm: Sequence[float], *, mode_area: float, tol: float = 0.01, **kw) -> dict:
    """The mean depletion fraction over gas pressure (mbar at 293 K) and jet length (mm), with ``n_atoms`` = density x
    ``mode_area`` (cm^2) x length; the other arguments are those of :func:`slab_depletion`.  Returns the grid, the
    verdicts of ``fixed_driver_validity`` and per pressure the length at which the depletion reaches ``tol``
    (interpolated in log-log; nan if not reached on the grid)."""
    from .backaction_mixture import fixed_driver_validity
    P = np.asarray(pressures_mbar, float)
    L = np.asarray(lengths_mm, float)
    eps = np.empty((P.size, L.size))
    for i, p in enumerate(P):
        for j, ell in enumerate(L):
            n_at = p * LOSCHMIDT_CM3_PER_MBAR * float(mode_area) * ell * 0.1
            eps[i, j] = slab_depletion(n_atoms=n_at, length_mm=ell, **kw)["depletion_fraction"]
    verdict = np.array([[fixed_driver_validity(e, tol)["verdict"] for e in row] for row in eps])
    l_tol = np.full(P.size, np.nan)
    for i in range(P.size):
        e = eps[i]
        k = np.nonzero((e[:-1] < tol) & (e[1:] >= tol))[0]
        if k.size:
            k = int(k[0])
            l_tol[i] = float(np.exp(np.interp(np.log(tol), np.log(e[k:k + 2]), np.log(L[k:k + 2]))))
        elif e[0] >= tol:
            l_tol[i] = float(L[0]) if e[0] == tol else np.nan
    return {"pressures_mbar": P, "lengths_mm": L, "depletion_fraction": eps, "verdict": verdict, "length_at_tolerance_mm": l_tol,
            "tolerance": float(tol)}


def _kitten(alpha: complex, d: complex) -> tuple:
    """The kitten |alpha + d> - <alpha|alpha + d>|alpha> as (amplitudes, coefficients, norm^2)."""
    from ..qed.conditioning import coherent_overlap
    xi = coherent_overlap(alpha, alpha + d)
    return np.array([alpha + d, alpha], complex), np.array([1.0, -xi], complex), float(1.0 - abs(xi) ** 2)


def cat_fidelity(alphas: Sequence[complex], weights: Sequence[float], deltas, *, click_probabilities=None, frame: str = "fixed",
                 reference: Optional[tuple] = None) -> dict:
    """F = <cat|rho_c|cat> of the conditioned driver (module docstring).  ``reference`` = (alpha_ref, d_ref) is the
    ideal kitten (default: the weighted mean amplitude and the weighted mean shift of the conditioned shots; in the
    shot-locked frame alpha_ref = 0).  Returns the fidelity, the reference and the conditioned weights."""
    from ..qed.conditioning import coherent_overlap
    if frame not in ("fixed", "shot"):
        raise ValueError("frame is 'fixed' or 'shot'")
    a = np.asarray(alphas, complex).reshape(-1)
    d = np.broadcast_to(np.asarray(deltas, complex), a.shape)
    w = np.asarray(weights, float) * (np.ones(a.size) if click_probabilities is None else np.asarray(click_probabilities, float))
    w = w / w.sum()
    centres = a if frame == "fixed" else np.zeros_like(a)
    if reference is None:
        reference = (complex(w @ centres), complex(w @ d))
    ra, rc, rn = _kitten(complex(reference[0]), complex(reference[1]))
    F = 0.0
    for ak, dk, wk in zip(centres, d, w):
        if wk <= 0:
            continue
        ka, kc, kn = _kitten(complex(ak), complex(dk))
        ov = sum(np.conj(rc[i]) * kc[j] * coherent_overlap(ra[i], ka[j]) for i in range(2) for j in range(2))
        F += wk * abs(ov) ** 2 / (rn * kn)
    return {"fidelity": float(F), "reference": (complex(reference[0]), complex(reference[1])), "weights": w, "frame": frame}
