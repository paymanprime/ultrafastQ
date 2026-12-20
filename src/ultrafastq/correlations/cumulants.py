# SPDX-License-Identifier: MIT
"""The cumulant ladder: connected correlation functions of a source, contracted on the fly.

A source exposes *contractions* of its connected correlation functions
against mode functions — never the tensors.  Order 1 gives the displacement,
order 2 the Gaussian state (the one covariance builder), order 3 the first
non-Gaussian signature.  The Gaussianity deficit ‖κ₃‖/‖κ₂‖^{3/2} says which
rung a source needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..capability import UnsupportedCapability
from ..modes import Mode
from ..numerics import quadrature
from ..states.protocol import Moments


@dataclass(frozen=True)
class Cumulants:
    """Connected correlation functions of a source, available as contractions.

    ``contract(n, phases)`` returns the n-th connected cumulant of the field
    operators for the given mode functions (``phases[q] = e^{i ω_q t}`` on the
    grid); ``order`` is the highest order the source can provide.
    """

    order: int
    modes: tuple
    grid: np.ndarray
    contract: Callable[[int, np.ndarray], np.ndarray]
    coupling: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @property
    def n_modes(self) -> int:
        return len(self.modes)

    def phases(self) -> np.ndarray:
        return np.exp(1j * np.outer([m.center for m in self.modes], self.grid))

    def moments(self, order: int = 2) -> Moments:
        """Displacement and second moments in the library's convention (time-ordered pair moment)."""
        if order > 2:
            raise UnsupportedCapability("Moments carries first and second moments; use third() for the next rung")
        E = self.phases()
        alpha = self.contract(1, E)
        N, M = self.contract(2, E)
        return Moments(alpha, N, M, 2, self.modes)

    def third(self, mode: int = 0) -> complex:
        """κ₃ = ⟨(δa)³⟩ of one mode: the third connected cumulant of the field amplitude."""
        if self.order < 3:
            raise UnsupportedCapability(f"this source provides cumulants to order {self.order}")
        E = self.phases()
        return complex(self.contract(3, E[mode:mode + 1])[0])

    def third_mixed(self, mode: int = 0) -> complex:
        """κ₂₁ = ⟨δa† δa δa⟩: the mixed third connected cumulant (normally ordered; every ordering of a central third
        moment agrees).  Together with κ₃ it fixes all four third quadrature cumulants of the mode."""
        if self.order < 3:
            raise UnsupportedCapability(f"this source provides cumulants to order {self.order}")
        E = self.phases()
        out = self.contract(-3, E[mode:mode + 1])
        return complex(out[0])

    def third_quadrature_cumulants(self, mode: int = 0) -> dict:
        """κ_xxx, κ_xxp, κ_xpp, κ_ppp from κ₃ = ⟨δa³⟩ and κ₂₁ = ⟨δa†δaδa⟩ (x = (a + a†)/√2, p = (a − a†)/(i√2))."""
        k3, k21 = self.third(mode), self.third_mixed(mode)
        s2 = np.sqrt(2.0)
        return {"xxx": float(np.real(k3 + 3 * k21) / s2), "ppp": float(-np.imag(k3 - 3 * k21) / s2),
                "xxp": float(np.imag(k3 + k21) / s2), "xpp": float(-np.real(k3 - k21) / s2)}

    def deficit(self, mode: int = 0) -> float:
        """Gaussianity deficit |κ₃| / |κ₂|^{3/2} with κ₂ = |M| the pair moment (zero for any Gaussian source)."""
        m = self.moments()
        k2 = max(abs(m.pair[mode, mode]), float(np.real(m.normal[mode, mode])))
        k3 = abs(self.third(mode))
        if k2 <= 0.0:
            return 0.0 if k3 <= 0.0 else float("inf")        # a c-number source: no second cumulant, no third
        return float(k3 / k2 ** 1.5)

    def to_state(self, rep: str = "G", **budget: Any) -> Any:
        from ..gaussian_multimode import MultimodeGaussianState
        if rep != "G":
            raise UnsupportedCapability("the cumulant ladder builds Gaussian states at this rung; the LCoG constructor "
                                        "from third cumulants is the next rung of the ladder")
        m = self.moments()
        st = MultimodeGaussianState.from_moments(m.alpha, m.normal, m.pair)
        st.modes = self.modes
        return st

    def classify(self, *, tol_alpha: float = 1e-12, tol_pair: float = 1e-12, tol_deficit: float = 1e-3) -> dict:
        """Which cumulant is the first non-zero one: coherent (order 1), squeezed/Gaussian (order 2), non-Gaussian."""
        m = self.moments()
        has_pair = np.abs(m.pair).max() > tol_pair or np.abs(m.normal).max() > tol_pair
        out = {"displacement": float(np.abs(m.alpha).max()), "pair": float(np.abs(m.pair).max()),
               "normal": float(np.real(np.diag(m.normal)).max())}
        if self.order >= 3:
            out["deficit"] = self.deficit()
        if not has_pair:
            out["kind"] = "coherent" if out["displacement"] > tol_alpha else "vacuum"
        elif self.order >= 3 and out["deficit"] > tol_deficit:
            out["kind"] = "non_gaussian"
        else:
            out["kind"] = "gaussian"
        return out


def _weights(grid: np.ndarray) -> np.ndarray:
    return quadrature.weights(np.asarray(grid, dtype=float))


def cumulants_from_kernel(d_mean: np.ndarray, kernel: np.ndarray, grid: np.ndarray, modes: tuple, coupling: float,
                          *, three_point: Optional[Callable] = None, three_point_mixed: Optional[Callable] = None) -> Cumulants:
    """Order-2 (and, with a three-point provider, order-3) cumulants of a dipole source.

    ``kernel[k, j] = ⟨d(t_k) d(t_j)⟩_c`` (Hermitian, ``t_k ≥ t_j`` below the
    diagonal); ``three_point(pa, pb, pc, w)`` returns the phase-weighted cube
    sum of the time-ordered *full* three-point function ⟨T d d d⟩ for the
    weighted phase vectors ``pa, pb, pc``.
    """
    d = np.asarray(d_mean, dtype=complex)
    K = np.asarray(kernel, dtype=complex)
    t = np.asarray(grid, dtype=float)
    w = _weights(t)
    KT = np.tril(K, -1)
    KT = KT + KT.T + np.diag(np.diag(K))
    g = float(coupling)

    def contract(n: int, E: np.ndarray):
        Ew = E * w[None, :]
        if n == 1:
            return -1j * g * (Ew @ d)
        if n == 2:
            N = g**2 * (np.conj(Ew) @ K @ Ew.T)
            M = -(g**2) * (Ew @ KT @ Ew.T)
            return 0.5 * (N + N.conj().T), 0.5 * (M + M.T)
        if n == -3:
            if three_point_mixed is None:
                raise UnsupportedCapability("no mixed three-point provider for this source: kappa_21 needs <d(t3) T[d(t1) d(t2)]>")
            out = []
            for q in range(E.shape[0]):
                p = Ew[q]
                mixed_full = three_point_mixed(p)                                   # Σ conj(p_3) p_1 p_2 <d_3 T[d_1 d_2]>
                # <a† a a> = -i g^3 · mixed_full at leading order; subtract the disconnected parts
                m1 = -1j * g * (p @ d)
                m2 = -(g**2) * (p @ (KT + np.outer(d, d)) @ p)                         # <a a> full (time ordered)
                n_full = g**2 * (np.conj(p) @ (K + np.outer(d, d)) @ p)               # <a† a> full
                a_daa = -1j * g**3 * mixed_full
                out.append(a_daa - np.conj(m1) * m2 - 2.0 * m1 * n_full + 2.0 * abs(m1) ** 2 * m1)
            return np.array(out)
        if n == 3:
            if three_point is None:
                raise UnsupportedCapability("no three-point provider for this source")
            out = []
            for q in range(E.shape[0]):
                p = Ew[q]
                full3 = three_point(p, p, p)                                  # Σ p_a p_b p_c ⟨T d_a d_b d_c⟩
                two_full = p @ (KT + np.outer(d, d)) @ p                       # Σ p_a p_b ⟨T d_a d_b⟩
                one = p @ d
                out.append((-1j * g) ** 3 * (full3 - 3.0 * two_full * one + 2.0 * one**3))
            return np.array(out)
        raise UnsupportedCapability(f"order {n} not available")

    return Cumulants(3 if three_point is not None else 2, tuple(modes), t, contract, g,
                     {"source": "kernel", "time_order": "retarded", "mixed_third": three_point_mixed is not None})


def two_level_three_point(psi: np.ndarray, propagators: list, grid: np.ndarray) -> Callable:
    """Phase-weighted cube sums of ⟨T d(t_a) d(t_b) d(t_c)⟩ for a two-level emitter, from its pure-state trajectory.

    For ``t_a ≥ t_b ≥ t_c`` the ordered product ⟨d_a d_b d_c⟩ = L_a · Mid_b · R_c
    is separable in the outer indices, so the cube sum over the time-ordered
    function is an O(n²) accumulation of cumulative sums; the face and
    diagonal terms of the cube are counted with their own multiplicities.
    """
    psi = np.asarray(psi, dtype=complex)
    n = psi.shape[0]
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    W = np.zeros((n, 2, 2), dtype=complex)                  # cumulative propagators U(t_k, 0)
    W[0] = np.eye(2)
    for k in range(1, n):
        W[k] = np.asarray(propagators[k - 1]) @ W[k - 1]
    Winv = np.conj(np.transpose(W, (0, 2, 1)))              # unitary: inverse = adjoint
    L = np.einsum("ki,ij,kjl->kl", np.conj(psi), sx, W)     # L_a = ψ_a† σx W_a          (n, 2)
    R = np.einsum("kij,jl,kl->ki", Winv, sx, psi)           # R_c = W_c† σx ψ_c          (n, 2)
    Mid = np.einsum("kij,jl,klm->kim", Winv, sx, W)         # Mid_b = W_b† σx W_b        (n, 2, 2)

    def cube_sum(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray) -> complex:
        # ordered sums over a >= b >= c with cumulative vectors; then the multiplicity corrections
        cumL = np.cumsum((pa[:, None] * L)[::-1], axis=0)[::-1]     # Σ_{a>=b} pa_a L_a   (n, 2)
        cumR = np.cumsum(pc[:, None] * R, axis=0)                   # Σ_{c<=b} pc_c R_c   (n, 2)
        ordered = np.einsum("bi,bij,bj->b", cumL, Mid, cumR) * pb   # Σ_{a>=b, c<=b}
        s_ge = ordered.sum()
        diag_ab = np.einsum("bi,bij,bj->b", pa[:, None] * L, Mid, cumR) * pb          # a = b >= c
        diag_bc = np.einsum("bi,bij,bj->b", cumL, Mid, pc[:, None] * R) * pb          # a >= b = c
        diag_all = np.einsum("bi,bij,bj->b", pa[:, None] * L, Mid, pc[:, None] * R) * pb
        s_ab, s_bc, s_all = diag_ab.sum(), diag_bc.sum(), diag_all.sum()
        # cube over the T-ordered tensor = 6·Σ_{a>b>c} + 3·Σ_{a=b>c} + 3·Σ_{a>b=c} + Σ_{a=b=c}
        strict = s_ge - s_ab - s_bc + s_all
        return complex(6.0 * strict + 3.0 * (s_ab - s_all) + 3.0 * (s_bc - s_all) + s_all)

    def mixed_sum(p: np.ndarray) -> complex:
        # ket side: Σ_{t1,t2} p_1 p_2 T[d_1 d_2] = 2 Σ_{t1>t2} + Σ_{t1=t2}; separable through cumulative sums
        cumR = np.cumsum(p[:, None] * R, axis=0)                               # Σ_{t2<=t1} p_2 R_2      (n, 2)
        ket = 2.0 * np.einsum("bij,bj->bi", Mid, cumR) * p[:, None] - np.einsum("bij,bj->bi", Mid, p[:, None] * R) * p[:, None]
        V = ket.sum(axis=0)                                                    # (2,)
        return complex(np.sum(np.conj(p)[:, None] * L, axis=0) @ V)           # bra side: Σ conj(p_3) L_3

    cube_sum.mixed = mixed_sum
    return cube_sum


def cumulants_from_two_level_oracle(oracle: dict, modes: Optional[tuple] = None) -> Cumulants:
    """Order-3 cumulants of the driven two-level emitter of the identity registry's oracle."""
    modes = modes or (Mode("frequency", 0, center=float(oracle["omega_c"])),)
    tp = two_level_three_point(oracle["psi"], oracle["propagators"], oracle["t"])
    return cumulants_from_kernel(oracle["d_mean"], oracle["kernel"], oracle["t"], modes, oracle["g"], three_point=tp,
                                 three_point_mixed=tp.mixed)


def n_emitter_scaling(source: Cumulants, n_emitters: int) -> Cumulants:
    """The cumulants of N identical, independently driven emitters coupled to the same mode (Heisenberg-picture
    multi-emitter law): every connected cumulant of the field is N times the single-emitter one, so the displacement,
    the pair moment (and with it the squeezing coefficient |M| − N) and the third cumulant all scale linearly with N,
    while the Gaussianity deficit |κ₃|/|κ₂|^{3/2} falls as 1/√N — the many-emitter field becomes more Gaussian."""
    N = float(n_emitters)
    base = source.contract

    def contract(n: int, E: np.ndarray):
        out = base(n, E)
        if n == 2:
            return N * out[0], N * out[1]
        return N * np.asarray(out)

    return Cumulants(source.order, source.modes, source.grid, contract, source.coupling,
                     {**dict(source.meta), "n_emitters": int(n_emitters), "scaling": "linear_in_N"})


def anti_bunching_condition(source: Cumulants, mode: int = 0) -> dict:
    """Second-order coherence of the emitted mode at second order and the deficit that says whether the third rung is
    needed: for a Gaussian state g2(0) = 1 + (N² + |M|² + 2 Re(α*² M) + ...)/n̄² with n̄ = N + |α|²; anti-bunching
    (g2 < 1) cannot occur at the Gaussian rung, so a deficit above the stated threshold flags the non-Gaussian route."""
    m = source.moments()
    a, N, M = m.alpha[mode], float(np.real(m.normal[mode, mode])), m.pair[mode, mode]
    nbar = N + abs(a) ** 2
    g2 = 1.0 + (N**2 + abs(M) ** 2 + 2 * N * abs(a) ** 2 + 2 * np.real(np.conj(a) ** 2 * M)) / max(nbar**2, 1e-300)
    d = source.deficit(mode) if source.order >= 3 else float("nan")
    return {"g2_gaussian": float(g2), "anti_bunching_possible_at_order_2": False, "deficit": d,
            "needs_third_rung": bool(np.isfinite(d) and d > 1e-2)}


def validity_scan(source_factory, couplings, *, observable: str = "squeezing_coefficient", **kw) -> dict:
    """Where the second-order (Gaussian) rung stops being accurate for a source family: for each coupling the
    source's order-2 field is compared with its exact joint route (``exact_joint``), and the deviation of the chosen
    observable is reported against the emitted photon number."""
    out = {"coupling": [], "n_emitted": [], "order2": [], "exact": [], "relative_deviation": []}
    for g in couplings:
        src = source_factory(g)
        m2 = src.cumulants(2).moments()
        joint = src.exact_joint(**kw)
        me = joint.field_moments()
        if observable == "squeezing_coefficient":
            a, b = m2.squeezing_coefficient(), me.squeezing_coefficient()
        elif observable == "pair_moment":
            a, b = abs(m2.pair[0, 0]), abs(me.pair[0, 0])
        else:
            a, b = float(np.real(m2.normal[0, 0])), float(np.real(me.normal[0, 0]))
        out["coupling"].append(float(g))
        out["n_emitted"].append(float(np.real(me.normal[0, 0])))
        out["order2"].append(float(a))
        out["exact"].append(float(b))
        out["relative_deviation"].append(float(abs(a - b) / max(abs(b), 1e-300)))
    out = {k: np.asarray(v) for k, v in out.items()}
    ok = out["relative_deviation"] < 0.05
    out["max_coupling_at_5_percent"] = float(out["coupling"][ok].max()) if ok.any() else float("nan")
    return out


__all__ = ["Cumulants", "cumulants_from_kernel", "two_level_three_point", "cumulants_from_two_level_oracle", "n_emitter_scaling",
           "anti_bunching_condition", "validity_scan"]
